import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from fraud_detection.contracts import Transaction
from fraud_detection.stream import (
    RetryableScoringError,
    StreamMetrics,
    StreamProcessor,
    StreamSettings,
)

TRANSACTION = Transaction(
    transaction_id="tx1",
    account_id="acct1",
    occurred_at_ms=123456,
    region="kz",
    amount_usd_minor=500,
    currency="KZT",
    merchant_category="5411",
    cross_border=False,
)
DECISION = {
    "transaction_id": "tx1",
    "region": "kz",
    "score": 0.2,
    "action": "allow",
    "reason": "model",
    "model_version": "champion-1",
    "duplicate": False,
}


def _response(status, payload):
    return httpx.Response(status, stream=httpx.ByteStream(json.dumps(payload).encode()))


def _message(value: bytes, key: bytes = b"acct1"):
    message = Mock()
    message.value.return_value = value
    message.key.return_value = key
    message.topic.return_value = "in"
    message.partition.return_value = 2
    message.offset.return_value = 5
    return message


def _processor(handler):
    order = []
    consumer, producer = Mock(), Mock()

    def produce(topic, *, key, value, on_delivery):
        order.append((topic, key, value))
        on_delivery(None, None)

    def commit(**_kwargs):
        order.append("commit")
        return [SimpleNamespace(error=None)]

    producer.produce.side_effect = produce
    producer.flush.return_value = 0
    consumer.commit.side_effect = commit
    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = StreamSettings("in", "out", "dlq", "group", "http://scorer/v1/score")
    return StreamProcessor(settings, client, consumer, producer, StreamMetrics()), order


def test_decision_delivery_precedes_commit():
    processor, order = _processor(lambda request: _response(200, DECISION))
    with processor.client:
        processor.handle(_message(TRANSACTION.model_dump_json().encode()))
    assert order[0][0:2] == ("out", b"kz:acct1:tx1")
    assert order[1] == "commit"


@pytest.mark.parametrize(
    "key,raw", [(b"wrong", TRANSACTION.model_dump_json().encode()), (b"acct1", b"secrets")]
)
def test_invalid_record_dead_letters_only_source_metadata(key, raw):
    def unexpected(_request):
        pytest.fail("Invalid event reached scoring API")

    processor, order = _processor(unexpected)
    with processor.client:
        processor.handle(_message(raw, key))
    assert order[0][0:2] == ("dlq", b"in:2:5")
    assert raw not in order[0][2]
    assert order[1] == "commit"


@pytest.mark.parametrize(
    "status,body",
    [
        (503, {}),
        (200, {**DECISION, "transaction_id": "wrong"}),
        (200, {**DECISION, "reason": "late_event", "score": None, "model_version": None}),
    ],
)
def test_scorer_failure_leaves_offset_uncommitted(status, body):
    processor, order = _processor(lambda request: _response(status, body))
    with processor.client, pytest.raises(RetryableScoringError):
        processor.handle(_message(TRANSACTION.model_dump_json().encode()))
    assert order == []


def test_publish_failure_leaves_offset_uncommitted():
    processor, order = _processor(lambda request: _response(200, DECISION))
    processor.producer.flush.return_value = 1
    with processor.client, pytest.raises(RetryableScoringError):
        processor.handle(_message(TRANSACTION.model_dump_json().encode()))
    assert len(order) == 1


def test_oversized_scorer_body_leaves_offset_uncommitted():
    processor, order = _processor(
        lambda request: httpx.Response(200, stream=httpx.ByteStream(b"a" * 4097))
    )
    with processor.client, pytest.raises(RetryableScoringError):
        processor.handle(_message(TRANSACTION.model_dump_json().encode()))
    assert order == []
