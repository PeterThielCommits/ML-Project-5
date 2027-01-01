"""Regional champion and isolated shadow HTTP services."""

import hmac
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from time import time_ns
from typing import Literal, cast, get_args

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.exceptions import RedisError
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fraud_detection.contracts import Decision, Features, Reason, Region, Transaction
from fraud_detection.features import (
    EventConflict,
    FeatureStore,
    LateEvent,
    RedisFeatureStore,
    StateCapacityExceeded,
)
from fraud_detection.metrics import DriftWindow, ServingMetrics
from fraud_detection.model import ModelBundle
from fraud_detection.shadow import ShadowQueue, ShadowRequest, ShadowResult

Role = Literal["champion", "shadow"]


@dataclass(frozen=True, slots=True)
class Settings:
    role: Role
    model_dir: Path
    redis_url: str | None = None
    region: Region | None = None
    api_token: str | None = None
    shadow_url: str | None = None
    shadow_token: str | None = None
    max_event_age_seconds: int = 86_400
    max_future_seconds: int = 60

    @classmethod
    def from_env(cls) -> "Settings":
        role = os.getenv("FRAUD_ROLE", "champion")
        region = os.getenv("FRAUD_REGION") or None
        if role not in get_args(Role) or (region is not None and region not in get_args(Region)):
            raise ValueError("Invalid FRAUD_ROLE or FRAUD_REGION")
        max_age = int(os.getenv("FRAUD_MAX_EVENT_AGE_SECONDS", "86400"))
        max_future = int(os.getenv("FRAUD_MAX_FUTURE_SECONDS", "60"))
        if not 0 <= max_age <= 86_400 or not 0 <= max_future <= 300:
            raise ValueError("Event age and clock tolerance are outside supported bounds")
        api_token = os.getenv("FRAUD_API_TOKEN") or None
        shadow_token = os.getenv("FRAUD_SHADOW_TOKEN") or None
        shadow_url = os.getenv("FRAUD_SHADOW_URL") or None
        if os.getenv("FRAUD_REQUIRE_AUTH") == "1":
            if role == "champion" and (not api_token or (shadow_url and not shadow_token)):
                raise ValueError("Scoring and shadow credentials must be configured")
            if role == "shadow" and not shadow_token:
                raise ValueError("Shadow credentials must be configured")
        return cls(
            role=cast(Role, role),
            model_dir=Path(os.getenv("FRAUD_MODEL_DIR", f"artifacts/{role}")),
            redis_url=os.getenv("FRAUD_REDIS_URL"),
            region=cast(Region | None, region),
            api_token=api_token,
            shadow_url=shadow_url,
            shadow_token=shadow_token,
            max_event_age_seconds=max_age,
            max_future_seconds=max_future,
        )


@dataclass(slots=True)
class Runtime:
    settings: Settings
    model: ModelBundle
    metrics: ServingMetrics
    store: FeatureStore | None
    drift: DriftWindow | None
    shadow: ShadowQueue | None


class ScoringRequests:
    """Limit scoring request size before decoding and time the full HTTP operation."""

    def __init__(self, app: ASGIApp, metrics: ServingMetrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path")
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or path
            not in {
                "/v1/score",
                "/internal/shadow",
            }
        ):
            await self.app(scope, receive, send)
            return
        route = "score" if path == "/v1/score" else "shadow"
        with self.metrics.duration.labels(route).time():
            body: bytearray | None = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body.extend(message.get("body", b""))
                if len(body) > 4096:
                    await JSONResponse({"detail": "Request body too large"}, status_code=413)(
                        scope,
                        receive,
                        send,
                    )
                    return
                if not message.get("more_body", False):
                    break

            async def replay() -> Message:
                nonlocal body
                if body is None:
                    return await receive()
                payload = bytes(body)
                body = None
                return {"type": "http.request", "body": payload, "more_body": False}

            await self.app(scope, replay, send)


def _authorize(request: Request, token: str | None) -> None:
    if token is None:
        return
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.encode(), token.encode()):
        raise HTTPException(401, "Authorization required", headers={"WWW-Authenticate": "Bearer"})


def _predict(model: ModelBundle, features: Features) -> ShadowResult:
    score = model.predict_proba(features)
    return ShadowResult(
        model_version=model.version,
        score=score,
        action="review" if score >= model.threshold else "allow",
    )


def _review(transaction: Transaction, reason: Reason) -> Decision:
    return Decision(
        transaction_id=transaction.transaction_id,
        region=transaction.region,
        score=None,
        action="review",
        reason=reason,
        model_version=None,
    )


def create_app(
    settings: Settings | None = None,
    *,
    store: FeatureStore | None = None,
    model: ModelBundle | None = None,
) -> FastAPI:
    metrics = ServingMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or Settings.from_env()
        bundle = model if model is not None else ModelBundle.load(config.model_dir)
        feature_store = store
        if config.role == "champion" and feature_store is None:
            if not config.redis_url:
                raise ValueError("FRAUD_REDIS_URL is required for the champion")
            feature_store = RedisFeatureStore(config.redis_url)
        drift = shadow = None
        if config.role == "champion":
            drift = DriftWindow(bundle.drift_reference, metrics, bundle.version)
            if config.shadow_url:
                shadow = ShadowQueue(config.shadow_url, config.shadow_token, metrics)
        app.state.runtime = Runtime(config, bundle, metrics, feature_store, drift, shadow)
        try:
            yield
        finally:
            if shadow is not None:
                shadow.close()
            if isinstance(feature_store, RedisFeatureStore) and store is None:
                feature_store.close()

    application = FastAPI(title="Fraud Risk Scoring", version="1.0", lifespan=lifespan)
    application.router.redirect_slashes = False
    application.add_middleware(ScoringRequests, metrics=metrics)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "Invalid request body"}, status_code=422)

    @application.get("/healthz", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/readyz", include_in_schema=False)
    def ready(request: Request) -> dict[str, str]:
        runtime: Runtime = request.app.state.runtime
        if runtime.store is not None:
            try:
                if not runtime.store.ping():
                    raise HTTPException(503, "Feature store unavailable")
            except RedisError as error:
                raise HTTPException(503, "Feature store unavailable") from error
        return {"status": "ready"}

    @application.get("/metrics", include_in_schema=False)
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @application.post("/v1/score")
    def score(transaction: Transaction, request: Request) -> Decision:
        runtime: Runtime = request.app.state.runtime
        if runtime.settings.role != "champion" or runtime.store is None:
            raise HTTPException(404, "Scoring route unavailable")
        _authorize(request, runtime.settings.api_token)
        if runtime.settings.region and transaction.region != runtime.settings.region:
            raise HTTPException(422, "Transaction belongs to a different home region")
        age = time_ns() // 1_000_000 - transaction.occurred_at_ms
        if age < -1000 * runtime.settings.max_future_seconds:
            raise HTTPException(422, "Transaction event time exceeds clock tolerance")
        stale = age > 1000 * runtime.settings.max_event_age_seconds
        try:
            try:
                observation = runtime.store.begin_scoring(transaction, ingest=not stale)
            except LateEvent:
                observation = _review(transaction, "late_event")
            except StateCapacityExceeded:
                observation = _review(transaction, "state_capacity")
            if observation is None:
                observation = _review(transaction, "stale_event")

            if isinstance(observation, Decision):
                decision = (
                    observation
                    if observation.duplicate
                    else runtime.store.commit_decision(
                        transaction,
                        observation,
                    )
                )
            else:
                prediction = _predict(runtime.model, observation.features)
                decision = runtime.store.commit_decision(
                    transaction,
                    Decision(
                        transaction_id=transaction.transaction_id,
                        region=transaction.region,
                        score=prediction.score,
                        action=prediction.action,
                        reason="model",
                        model_version=prediction.model_version,
                    ),
                )
                if not decision.duplicate:
                    runtime.metrics.score.labels(prediction.model_version).observe(prediction.score)
                    if runtime.drift is not None:
                        runtime.drift.observe(observation.features)
                    if runtime.shadow is not None:
                        runtime.shadow.submit(observation.features, prediction)
        except EventConflict as error:
            raise HTTPException(409, "Conflicting transaction identifier") from error
        except RedisError as error:
            runtime.metrics.failures.labels("feature_store").inc()
            raise HTTPException(503, "Feature store unavailable") from error

        runtime.metrics.decisions.labels(decision.action, decision.reason).inc()
        return decision

    @application.post("/internal/shadow", include_in_schema=False)
    def score_shadow(payload: ShadowRequest, request: Request) -> ShadowResult:
        runtime: Runtime = request.app.state.runtime
        if runtime.settings.role != "shadow":
            raise HTTPException(404, "Shadow route unavailable")
        _authorize(request, runtime.settings.shadow_token)
        return _predict(runtime.model, payload.features)

    return application


app = create_app()
