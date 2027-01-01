import asyncio
import json
from time import monotonic

import httpx
import pytest

from fraud_detection.contracts import Features
from fraud_detection.metrics import ServingMetrics
from fraud_detection.shadow import ShadowJob, ShadowQueue, ShadowResult

FEATURES = Features(
    amount_log=5.0,
    cross_border=0,
    count_5m=1,
    count_1h=2,
    amount_sum_1h_log=6.0,
    account_new=0,
)
CHAMPION = ShadowResult(model_version="baseline", score=0.1, action="allow")


@pytest.mark.parametrize("scenario", ["compared", "oversized", "timeout"])
def test_shadow_comparison_is_bounded_and_uses_only_features(scenario):
    metrics = ServingMetrics()
    queue = ShadowQueue("http://shadow/internal/shadow", None, metrics)
    queue.close()

    async def answer(request):
        assert json.loads(request.content) == {
            "feature_schema_version": 1,
            "features": FEATURES.model_dump(),
        }
        if scenario == "timeout":
            await asyncio.sleep(0.03)
        body = json.dumps({"model_version": "candidate", "score": 0.8, "action": "review"}).encode()
        if scenario == "oversized":
            body = b"x" * 4097
        return httpx.Response(200, stream=httpx.ByteStream(body))

    async def compare():
        transport = httpx.MockTransport(answer)
        async with httpx.AsyncClient(transport=transport) as client:
            await queue._compare(client, ShadowJob(FEATURES, CHAMPION, monotonic()), 0.01)

    asyncio.run(compare())
    outcome = "compared" if scenario == "compared" else "error"
    assert (
        metrics.registry.get_sample_value("fraud_shadow_attempts_total", {"outcome": outcome}) == 1
    )
    if outcome == "compared":
        labels = {"champion": "baseline", "candidate": "candidate"}
        assert metrics.registry.get_sample_value("fraud_shadow_disagreements_total", labels) == 1


def test_shadow_queue_reports_saturation():
    metrics = ServingMetrics()
    queue = ShadowQueue("http://shadow/internal/shadow", None, metrics, max_pending=1)
    queue.close()
    queue.submit(FEATURES, CHAMPION)
    queue.submit(FEATURES, CHAMPION)
    assert (
        metrics.registry.get_sample_value("fraud_shadow_attempts_total", {"outcome": "dropped"})
        == 1
    )
