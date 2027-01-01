from pathlib import Path
from time import time_ns
from typing import cast

from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from fraud_detection.api import Settings, create_app
from fraud_detection.contracts import FEATURE_NAMES, Features
from fraud_detection.features import MemoryFeatureStore
from fraud_detection.metrics import DriftWindow, ServingMetrics, population_stability_index
from fraud_detection.model import HistogramReference, ModelBundle


class FixedModel:
    version = "test-1"
    threshold = 0.5
    drift_reference = {
        name: HistogramReference(edges=(0.5,), proportions=(0.5, 0.5)) for name in FEATURE_NAMES
    }

    def predict_proba(self, features: Features) -> float:
        return 0.9 if features.cross_border else 0.1


MODEL = cast(ModelBundle, FixedModel())


def payment(**overrides):
    return {
        "transaction_id": "transaction-1",
        "account_id": "account-1",
        "occurred_at_ms": time_ns() // 1_000_000 - 1000,
        "amount_usd_minor": 1250,
        "currency": "KZT",
        "region": "kz",
        "merchant_category": "5411",
        "cross_border": False,
        **overrides,
    }


def test_champion_auth_region_validation_and_deduplication():
    config = Settings("champion", Path("unused"), region="kz", api_token="unit-test-token")
    with TestClient(create_app(config, store=MemoryFeatureStore(), model=MODEL)) as client:
        valid = payment()
        auth = {"Authorization": "Bearer unit-test-token"}
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200
        assert client.post("/v1/score", json=valid).status_code == 401
        assert client.post("/v1/score", json=payment(region="eu"), headers=auth).status_code == 422
        assert client.post(
            "/v1/score", json=payment(amount_usd_minor="1250"), headers=auth
        ).json() == {
            "detail": "Invalid request body",
        }
        assert client.post("/v1/score", content=b"x" * 4097, headers=auth).status_code == 413
        first = client.post("/v1/score", json=valid, headers=auth)
        assert first.status_code == 200
        assert first.json() == {
            "transaction_id": "transaction-1",
            "region": "kz",
            "score": 0.1,
            "action": "allow",
            "reason": "model",
            "model_version": "test-1",
            "duplicate": False,
        }
        retry = client.post("/v1/score", json=valid, headers=auth)
        assert retry.json() == {**first.json(), "duplicate": True}
        conflict = client.post("/v1/score", json={**valid, "cross_border": True}, headers=auth)
        assert conflict.status_code == 409
        body = client.get("/metrics").text
        assert 'fraud_score_decisions_total{action="allow",reason="model"} 2.0' in body
        assert 'fraud_drift_window_samples{model_version="test-1"} 1.0' in body


def test_stale_late_future_and_capacity_outcomes():
    et = time_ns() // 1_000_000 - 5000
    config = Settings("champion", Path("unused"))
    with TestClient(
        create_app(config, store=MemoryFeatureStore(max_events=1), model=MODEL)
    ) as client:
        assert client.post("/v1/score", json=payment(occurred_at_ms=et)).status_code == 200
        earlier = payment(transaction_id="earlier", occurred_at_ms=et - 1)
        assert client.post("/v1/score", json=earlier).json()["reason"] == "late_event"
        later = payment(transaction_id="later", occurred_at_ms=et + 1)
        assert client.post("/v1/score", json=later).json()["reason"] == "state_capacity"
        stale = payment(transaction_id="old", occurred_at_ms=et - 86_400_000)
        assert client.post("/v1/score", json=stale).json()["reason"] == "stale_event"
        future = payment(transaction_id="future", occurred_at_ms=et + 120_000)
        assert client.post("/v1/score", json=future).status_code == 422


def test_unavailable_feature_store_retries_and_shadow_role():
    class Unavailable(MemoryFeatureStore):
        def ping(self):
            raise RedisConnectionError("unavailable")

        def observe(self, event):
            raise RedisConnectionError("unavailable")

    config = Settings("champion", Path("unused"))
    with TestClient(create_app(config, store=Unavailable(), model=MODEL)) as client:
        assert client.get("/readyz").status_code == 503
        assert client.post("/v1/score", json=payment()).status_code == 503
    payload = {
        "feature_schema_version": 1,
        "features": {
            "amount_log": 3.0,
            "cross_border": 1,
            "count_5m": 0,
            "count_1h": 0,
            "amount_sum_1h_log": 0.0,
            "account_new": 1,
        },
    }
    shadow = Settings("shadow", Path("unused"), shadow_token="shadow-unit-token")
    with TestClient(create_app(shadow, model=MODEL)) as client:
        assert client.get("/readyz").status_code == 200
        assert client.post("/v1/score", json=payment()).status_code == 404
        assert client.post("/internal/shadow", json=payload).status_code == 401
        auth = {"Authorization": "Bearer shadow-unit-token"}
        assert client.post("/internal/shadow", json=payload, headers=auth).json() == {
            "model_version": "test-1",
            "score": 0.9,
            "action": "review",
        }
        bad_version = {**payload, "feature_schema_version": 2}
        assert client.post("/internal/shadow", json=bad_version, headers=auth).status_code == 422


def test_drift_rolling_window_replaces_old_observations():
    assert population_stability_index((0.5, 0.5), [2, 2]) == 0
    metrics = ServingMetrics()
    monitor = DriftWindow(
        FixedModel.drift_reference, metrics, "test", size=2, minimum=2, refresh_every=1
    )
    low = Features(
        amount_log=0.1,
        cross_border=0,
        count_5m=0,
        count_1h=0,
        amount_sum_1h_log=0.0,
        account_new=1,
    )
    high = low.model_copy(update={"amount_log": 2.0})
    monitor.observe(low)
    monitor.observe(high)
    labels = {"feature": "amount_log", "model_version": "test"}
    assert metrics.registry.get_sample_value("fraud_drift_psi", labels) == 0
    monitor.observe(high)
    assert metrics.registry.get_sample_value("fraud_drift_psi", labels) > 0.25


def test_retry_keeps_original_decision_across_rollout_and_staleness(monkeypatch):
    import fraud_detection.api as api

    class NewModel(FixedModel):
        version = "new-model"

        def predict_proba(self, features: Features) -> float:
            return 0.99

    store = MemoryFeatureStore()
    config = Settings("champion", Path("unused"))
    event = payment()
    with TestClient(create_app(config, store=store, model=MODEL)) as client:
        original = client.post("/v1/score", json=event).json()
        assert original["action"] == "allow"
    monkeypatch.setattr(api, "time_ns", lambda: (event["occurred_at_ms"] + 86_400_001) * 1_000_000)
    with TestClient(create_app(config, store=store, model=cast(ModelBundle, NewModel()))) as client:
        assert client.post("/v1/score", json=event).json() == {**original, "duplicate": True}
        assert client.post("/v1/score", json={**event, "cross_border": True}).status_code == 409
