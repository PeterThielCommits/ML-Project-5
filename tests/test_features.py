import os
from concurrent.futures import ThreadPoolExecutor
from math import log1p
from uuid import uuid4

import pytest

from fraud_detection.contracts import Decision, Transaction
from fraud_detection.features import (
    EventConflict,
    FeatureObservation,
    LateEvent,
    MemoryFeatureStore,
    RedisFeatureStore,
    StateCapacityExceeded,
)


@pytest.fixture(params=["memory", pytest.param("redis", marks=pytest.mark.integration)])
def make_store(request):
    stores = []

    def create(**options):
        if request.param == "memory":
            return MemoryFeatureStore(**options)

        url = os.environ.get("FRAUD_TEST_REDIS_URL")
        if not url:
            pytest.skip("Set FRAUD_TEST_REDIS_URL to run against a dedicated Redis instance")
        store = RedisFeatureStore(url, retention_seconds=60, **options)
        stores.append(store)
        assert store.ping()
        return store

    yield create
    for store in stores:
        store.close()


@pytest.fixture
def make_event():
    account_id = uuid4().hex

    def create(number, at_ms, amount=100, **changes):
        return Transaction(
            **(
                {
                    "transaction_id": f"payment-{number}",
                    "account_id": account_id,
                    "occurred_at_ms": at_ms,
                    "region": "kz",
                    "amount_usd_minor": amount,
                    "currency": "KZT",
                    "merchant_category": "5499",
                    "cross_border": False,
                }
                | changes
            )
        )

    return create


@pytest.mark.parametrize("start", [0, 253_402_000_000_004])
def test_open_lower_windows_with_ties_and_no_current_event(make_store, make_event, start):
    store = make_store()
    first = store.observe(make_event(1, start)).features
    assert (first.count_5m, first.count_1h, first.amount_sum_1h_log, first.account_new) == (
        0,
        0,
        0.0,
        1,
    )
    store.observe(make_event(2, start + 3_300_000, 200))
    store.observe(make_event(3, start + 3_300_001, 300))
    fourth = store.observe(make_event(4, start + 3_600_000, 400, cross_border=True)).features
    assert fourth.vector() == (log1p(400), 1.0, 1.0, 2.0, log1p(500), 0.0)

    tied = store.observe(make_event(5, start + 3_600_000, 500)).features
    assert tied.vector() == (log1p(500), 0.0, 2.0, 3.0, log1p(900), 0.0)
    after_idle = store.observe(make_event(6, start + 7_200_000)).features
    assert (after_idle.count_1h, after_idle.amount_sum_1h_log, after_idle.account_new) == (
        0,
        0.0,
        1,
    )


def test_replay_preserves_original_snapshot_without_double_counting(make_store, make_event):
    store = make_store()
    first_event = make_event(1, 2_000)
    first = store.observe(first_event)
    store.observe(make_event(2, 3_000, amount=200))

    retry = store.observe(first_event)
    assert first.duplicate is False
    assert retry.duplicate is True
    assert retry.features == first.features
    with pytest.raises(EventConflict):
        store.observe(make_event(1, 2_000, currency="USD"))
    with pytest.raises(LateEvent):
        store.observe(make_event(3, 2_999, amount=500))

    next_features = store.observe(make_event(4, 3_000)).features
    assert next_features.count_1h == 2
    assert next_features.amount_sum_1h_log == log1p(300)


def test_account_scope_and_capacity_recover_when_old_history_expires(make_store, make_event):
    store = make_store(max_events=2)
    store.observe(make_event(1, 0))
    store.observe(make_event(2, 1))
    with pytest.raises(StateCapacityExceeded):
        store.observe(make_event(3, 2))

    independent = store.observe(make_event(1, 0, account_id=uuid4().hex))
    assert independent.duplicate is False
    assert independent.features.count_1h == 0

    recovered = store.observe(make_event(3, 3_600_000))
    assert recovered.features.count_1h == 1
    assert recovered.duplicate is False


def test_concurrent_retries_and_tied_events_are_serialized(make_store, make_event):
    store = make_store()
    event = make_event(1, 100)
    with ThreadPoolExecutor(max_workers=8) as pool:
        copies = list(pool.map(store.observe, [event] * 20))
        following = list(
            pool.map(store.observe, (make_event(number, 100) for number in range(2, 22)))
        )

    assert sum(not result.duplicate for result in copies) == 1
    assert all(result.features.count_1h == 0 for result in copies)
    assert sorted(result.features.count_1h for result in following) == list(range(1, 21))


def test_processing_time_retention_expires_retries_and_idle_state(monkeypatch, make_event):
    time_s = 0
    monkeypatch.setattr("fraud_detection.features.monotonic", lambda: time_s)
    store = MemoryFeatureStore(retention_seconds=10)
    first = make_event(1, 0)
    store.observe(first)
    time_s = 5
    store.observe(make_event(2, 1))

    time_s = 9
    assert store.observe(first).duplicate
    time_s = 10
    with pytest.raises(LateEvent):
        store.observe(first)

    time_s = 15
    assert store.observe(first).features.account_new == 1


@pytest.mark.parametrize("options", [{"max_events": 0}, {"retention_seconds": -1}])
def test_invalid_retention_and_capacity_are_rejected(options):
    with pytest.raises(ValueError):
        MemoryFeatureStore(**options)


def test_invalid_redis_timeout_is_rejected():
    with pytest.raises(ValueError):
        RedisFeatureStore("redis://localhost", timeout_seconds=0)


def test_first_decision_is_immutable_with_concurrent_writers(make_store, make_event):
    store = make_store()
    event = make_event(1, 1_000)
    assert isinstance(store.begin_scoring(event, ingest=True), FeatureObservation)

    def decide(rank):
        return store.commit_decision(
            event,
            Decision(
                transaction_id=event.transaction_id,
                region=event.region,
                score=rank / 10,
                action="allow",
                reason="model",
                model_version=f"version-{rank}",
            ),
        )

    with ThreadPoolExecutor(max_workers=6) as workers:
        decisions = list(workers.map(decide, range(6)))
    originals = [decision for decision in decisions if not decision.duplicate]
    assert len(originals) == 1
    canonical = originals[0].model_copy(update={"duplicate": True})
    assert all(decision == canonical for decision in decisions if decision.duplicate)
    assert store.begin_scoring(event, ingest=False) == canonical
    assert store.begin_scoring(event, ingest=True) == canonical
    with pytest.raises(EventConflict):
        store.begin_scoring(make_event(1, 1_000, amount=101), ingest=False)
