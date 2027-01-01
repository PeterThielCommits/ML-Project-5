"""Verify the running Compose stack from inside the stream worker."""

import json
import os
import re
import time
from copy import copy
from uuid import uuid4

import httpx
from confluent_kafka import Consumer, Message, Producer, TopicPartition


def receive(consumer: Consumer, predicate):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        message = consumer.poll(0.5)
        if message is None:
            continue
        if message.error():
            raise RuntimeError(str(message.error()))
        body = json.loads(message.value())
        if predicate(body):
            return body, message
    raise TimeoutError("Expected Kafka record did not arrive")


def publish(producer: Producer, topic: str, key: str, value: dict) -> Message:
    results = []
    producer.produce(
        topic,
        key=key.encode(),
        value=json.dumps(value).encode(),
        on_delivery=lambda error, message: results.append((error, message)),
    )
    if producer.flush(10) or not results or results[0][0] is not None:
        raise RuntimeError("Kafka did not acknowledge the test event")
    return results[0][1]


def observe_shadow(client: httpx.Client, base_url: str) -> float:
    response = client.get(f"{base_url}/metrics")
    response.raise_for_status()
    return sum(
        float(value)
        for value in re.findall(
            r'^fraud_shadow_attempts_total\{[^}]*outcome="compared"[^}]*\} ([\d.e+\-]+)$',
            response.text,
            re.MULTILINE,
        )
    )


def assign_at_end(consumer: Consumer, topics: list[str]) -> None:
    partitions = []
    for topic in topics:
        metadata = consumer.list_topics(topic, timeout=10).topics[topic]
        if metadata.error is not None:
            raise RuntimeError(str(metadata.error))
        for number in metadata.partitions:
            partition = TopicPartition(topic, number)
            _, high_offset = consumer.get_watermark_offsets(partition, timeout=10)
            partition.offset = high_offset
            partitions.append(partition)
    consumer.assign(partitions)


def main() -> None:
    run_id = uuid4().hex
    broker = os.environ["FRAUD_BROKER"]
    input_topic = os.environ["FRAUD_INPUT_TOPIC"]
    decisions_topic = os.environ["FRAUD_DECISIONS_TOPIC"]
    dlq_topic = os.environ["FRAUD_DLQ_TOPIC"]
    score_url = os.environ["FRAUD_SCORER_URL"]
    base_url = score_url.removesuffix("/v1/score")
    headers = {"Authorization": f"Bearer {os.environ['FRAUD_API_TOKEN']}"}
    event = {
        "transaction_id": f"smoke-api-{run_id}",
        "account_id": f"smoke-account-{run_id}",
        "occurred_at_ms": time.time_ns() // 1_000_000,
        "region": "kz",
        "amount_usd_minor": 15499,
        "currency": "KZT",
        "merchant_category": "5411",
        "cross_border": False,
    }
    consumer = Consumer({"bootstrap.servers": broker, "group.id": f"smoke-{run_id}"})
    producer = Producer({"bootstrap.servers": broker, "acks": "all"})
    try:
        with httpx.Client(timeout=5) as client:
            client.get(f"{base_url}/readyz").raise_for_status()
            shadow_start = observe_shadow(client, base_url)
            unauthorized = client.post(score_url, json=event)
            assert unauthorized.status_code in {401, 403}, unauthorized.status_code
            score = client.post(score_url, json=event, headers=headers)
            score.raise_for_status()
            assert score.json()["transaction_id"] == event["transaction_id"]
            assert score.json()["model_version"]
            retried = client.post(score_url, json=event, headers=headers)
            retried.raise_for_status()
            assert retried.json()["duplicate"] is True
            assert retried.json()["score"] == score.json()["score"]

            assign_at_end(consumer, [decisions_topic, dlq_topic])
            streamed = copy(event)
            streamed["transaction_id"] = f"smoke-kafka-{run_id}"
            publish(producer, input_topic, event["account_id"], streamed)
            decision, record = receive(
                consumer, lambda body: body.get("transaction_id") == streamed["transaction_id"]
            )
            assert decision["region"] == "kz" and decision["model_version"]
            assert decision["action"] in {"allow", "review"}
            expected_key = f"{event['region']}:{event['account_id']}:{streamed['transaction_id']}"
            assert record.key() == expected_key.encode()

            invalid = publish(producer, input_topic, event["account_id"], {"invalid": True})
            dead_letter, _ = receive(
                consumer,
                lambda body: (
                    body.get("topic") == input_topic
                    and body.get("partition") == invalid.partition()
                    and body.get("offset") == invalid.offset()
                ),
            )
            assert set(dead_letter) == {"topic", "partition", "offset", "reason"}

            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if observe_shadow(client, base_url) > shadow_start:
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError("No champion/shadow comparison was recorded")
    finally:
        consumer.close()
    print("Passed authenticated scoring, retry, Kafka decision, dead letter, and shadow checks")


if __name__ == "__main__":
    main()
