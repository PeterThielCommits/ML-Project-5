"""Best-effort, bounded fan-out of feature vectors to a separate shadow deployment."""

import asyncio
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.contracts import FEATURE_SCHEMA_VERSION, Action, Features
from fraud_detection.metrics import ServingMetrics


class ShadowRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    feature_schema_version: Literal[1] = FEATURE_SCHEMA_VERSION
    features: Features


class ShadowResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    model_version: str = Field(pattern=r"^[A-Za-z0-9._-]{1,80}$")
    score: float = Field(ge=0, le=1)
    action: Action


@dataclass(frozen=True, slots=True)
class ShadowJob:
    features: Features
    champion: ShadowResult
    enqueued_at: float


class ShadowQueue:
    def __init__(
        self,
        url: str,
        token: str | None,
        metrics: ServingMetrics,
        *,
        max_pending: int = 256,
        timeout_seconds: float = 0.15,
        max_age_seconds: float = 0.5,
    ) -> None:
        self.url = url
        self.headers = {"Accept-Encoding": "identity"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.metrics = metrics
        self.pending: Queue[ShadowJob] = Queue(maxsize=max_pending)
        self.timeout_seconds = timeout_seconds
        self.max_age_seconds = max_age_seconds
        self.stopped = Event()
        self.worker = Thread(target=self._work, name="shadow-scorer", daemon=True)
        self.worker.start()

    def submit(self, features: Features, champion: ShadowResult) -> None:
        try:
            self.pending.put_nowait(ShadowJob(features, champion, monotonic()))
        except Full:
            self.metrics.shadow_attempts.labels("dropped").inc()

    def _work(self) -> None:
        asyncio.run(self._process_queue())

    async def _process_queue(self) -> None:
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            headers=self.headers,
            trust_env=False,
        ) as client:
            while not self.stopped.is_set():
                try:
                    job = self.pending.get(timeout=0.1)
                except Empty:
                    continue
                remaining = self.max_age_seconds - (monotonic() - job.enqueued_at)
                if remaining <= 0:
                    self.metrics.shadow_attempts.labels("dropped").inc()
                else:
                    await self._compare(client, job, min(remaining, self.timeout_seconds))

    async def _compare(self, client: httpx.AsyncClient, job: ShadowJob, deadline: float) -> None:
        try:
            async with (
                asyncio.timeout(deadline),
                client.stream(
                    "POST",
                    self.url,
                    json=ShadowRequest(features=job.features).model_dump(mode="json"),
                ) as response,
            ):
                response.raise_for_status()
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ValueError("Unexpected shadow response encoding")
                body = bytearray()
                async for chunk in response.aiter_raw():
                    if len(body) + len(chunk) > 4096:
                        raise ValueError("Shadow response exceeded size limit")
                    body.extend(chunk)
                candidate = ShadowResult.model_validate_json(body)
        except (httpx.HTTPError, TimeoutError, ValueError):
            self.metrics.shadow_attempts.labels("error").inc()
            return
        versions = (job.champion.model_version, candidate.model_version)
        self.metrics.shadow_delta.labels(*versions).observe(
            abs(job.champion.score - candidate.score)
        )
        disagreement = self.metrics.shadow_disagreement.labels(*versions)
        if job.champion.action != candidate.action:
            disagreement.inc()
        self.metrics.shadow_attempts.labels("compared").inc()

    def close(self) -> None:
        self.stopped.set()
        self.worker.join(timeout=1.0)
        while True:
            try:
                self.pending.get_nowait()
            except Empty:
                break
            self.metrics.shadow_attempts.labels("dropped").inc()
