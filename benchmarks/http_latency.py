"""Measure warmed, closed-loop HTTP scoring with one account per concurrent client."""

import argparse
import asyncio
import json
import os
import platform
import statistics
import time
from collections import Counter
from math import ceil
from pathlib import Path
from uuid import uuid4

import httpx


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, ceil(len(ordered) * fraction) - 1)], 3)


async def benchmark(args: argparse.Namespace) -> dict:
    token = os.getenv("FRAUD_API_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    prefix = f"load-{uuid4().hex[:12]}"
    start_ms = time.time_ns() // 1_000_000 - 3_600_000
    duration_ms: list[float] = []
    outcomes: Counter[str] = Counter()
    concurrency = args.concurrency
    counts = [
        args.requests // concurrency + (lane < args.requests % concurrency)
        for lane in range(concurrency)
    ]
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)

    async with httpx.AsyncClient(
        timeout=3, limits=limits, headers=headers, trust_env=False
    ) as client:

        async def send(lane: int, index: int, record: bool) -> None:
            body = {
                "transaction_id": f"{prefix}-{lane}-{index}",
                "account_id": f"{prefix}-{lane}",
                "region": args.region,
                "occurred_at_ms": start_ms + 200 * index,
                "amount_usd_minor": 100 + (index * 431 + lane * 29) % 30_000,
                "currency": {"kz": "KZT", "eu": "EUR", "apac": "SGD", "na": "USD"}[args.region],
                "merchant_category": "5411",
                "cross_border": lane % 5 == 0,
            }
            start = time.perf_counter()
            try:
                response = await client.post(args.url, json=body)
                if response.is_success:
                    result = response.json()
                    status = "scored" if result.get("reason") == "model" else "fallback"
                else:
                    status = f"http_{response.status_code}"
            except (httpx.HTTPError, ValueError):
                status = "client_error"
            if record:
                outcomes[status] += 1
                if status == "scored":
                    duration_ms.append((time.perf_counter() - start) * 1000)
            elif status != "scored":
                raise RuntimeError(f"Warmup failed with outcome {status}")

        async def lane_run(lane: int, start: int, count: int, record: bool) -> None:
            for index in range(start, start + count):
                await send(lane, index, record)

        await asyncio.gather(
            *(lane_run(lane, 0, args.warmup, False) for lane in range(concurrency))
        )
        wall = time.perf_counter()
        await asyncio.gather(
            *(lane_run(lane, args.warmup, count, True) for lane, count in enumerate(counts))
        )
        elapsed = time.perf_counter() - wall

    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {
        "mode": "closed loop, one in-flight request per account",
        "region": args.region,
        "machine": platform.machine(),
        "platform": platform.system(),
        "logical_cpus_visible_to_client": cpu_count,
        "requests": args.requests,
        "concurrency": concurrency,
        "warmup_requests_per_account": args.warmup,
        "outcomes": dict(outcomes),
        "elapsed_seconds": round(elapsed, 3),
        "scored_per_second": round(len(duration_ms) / elapsed, 1),
        "latency_ms": {
            "mean": round(statistics.fmean(duration_ms), 3) if duration_ms else None,
            "p50": percentile(duration_ms, 0.5),
            "p95": percentile(duration_ms, 0.95),
            "p99": percentile(duration_ms, 0.99),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18080/v1/score")
    parser.add_argument("--region", default="kz", choices=("kz", "eu", "apac", "na"))
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.concurrency <= min(args.requests, 512) or args.warmup < 0:
        parser.error(
            "Require 1–512 clients, at least one request per client, and non-negative warmup"
        )
    if ceil(args.requests / args.concurrency) + args.warmup >= 10_000:
        parser.error("Keep each account below the active history cap")
    result = asyncio.run(benchmark(args))
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")
    if result["outcomes"].get("scored", 0) != args.requests:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
