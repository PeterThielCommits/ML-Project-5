"""Kafka ingestion with at-least-once decision publication and explicit offset commits."""

import json
import logging
import os
import signal
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from time import monotonic, time

import httpx
from confluent_kafka import Consumer, KafkaError, KafkaException, Message, Producer
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, start_http_server
from pydantic import ValidationError

from fraud_detection.contracts import Decision, Transaction

LOGGER = logging.getLogger(__name__)
MAX_EVENT_BYTES = 4096


@dataclass(frozen=True, slots=True)
class StreamSettings:
    input_topic: str
    decisions_topic: str
    dlq_topic: str
    consumer_group: str
    scorer_url: str
    token: str | None = None

    @classmethod
    def from_env(cls) -> "StreamSettings":
        settings = cls(
            input_topic=os.getenv("FRAUD_INPUT_TOPIC", "transactions.v1"),
            decisions_topic=os.getenv("FRAUD_DECISIONS_TOPIC", "fraud-decisions.v1"),
            dlq_topic=os.getenv("FRAUD_DLQ_TOPIC", "fraud-dead-letter.v1"),
            consumer_group=os.getenv("FRAUD_CONSUMER_GROUP", "fraud-scoring-v1"),
            scorer_url=os.getenv("FRAUD_SCORER_URL", "http://127.0.0.1:8000/v1/score"),
            token=os.getenv("FRAUD_API_TOKEN"),
        )
        if len({settings.input_topic, settings.decisions_topic, settings.dlq_topic}) != 3:
            raise ValueError("Input, decisions, and dead-letter topics must be distinct")
        return settings


def kafka_config() -> dict[str, str]:
    config = {"bootstrap.servers": os.getenv("FRAUD_BROKER", "127.0.0.1:9092")}
    for env_suffix, key in (
        ("SECURITY_PROTOCOL", "security.protocol"),
        ("SASL_MECHANISM", "sasl.mechanism"),
        ("SASL_USERNAME", "sasl.username"),
        ("SASL_PASSWORD", "sasl.password"),
        ("SSL_CA_LOCATION", "ssl.ca.location"),
    ):
        if value := os.getenv(f"FRAUD_KAFKA_{env_suffix}"):
            config[key] = value
    return config


class StreamMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.messages = Counter(
            "fraud_stream_messages",
            "Kafka records processed by outcome",
            ("outcome",),
            registry=self.registry,
        )
        for outcome in ("decision", "dead_letter", "failure"):
            self.messages.labels(outcome)
        self.duration = Histogram(
            "fraud_stream_processing_duration_seconds",
            "Record handling and commit latency",
            registry=self.registry,
        )
        self.last_commit = Gauge(
            "fraud_stream_last_commit_timestamp_seconds",
            "Time of the last successful offset commit",
            registry=self.registry,
        )
        self.event_age = Histogram(
            "fraud_stream_event_age_seconds",
            "Age of scored Kafka events at processing time",
            buckets=(0.01, 0.05, 0.1, 0.5, 1, 5, 30, 60, 300, 3600, 86400),
            registry=self.registry,
        )


class RetryableScoringError(RuntimeError):
    """Leave the offset uncommitted so Kafka can redeliver the input."""


class StreamProcessor:
    def __init__(
        self,
        settings: StreamSettings,
        client: httpx.Client,
        consumer: Consumer,
        producer: Producer,
        metrics: StreamMetrics,
    ) -> None:
        self.settings = settings
        self.client = client
        self.consumer = consumer
        self.producer = producer
        self.metrics = metrics

    def handle(self, message: Message) -> None:
        with self.metrics.duration.time():
            try:
                outcome = self._route(message)
                committed = self.consumer.commit(message=message, asynchronous=False)
                if not committed or any(partition.error is not None for partition in committed):
                    raise RetryableScoringError("Kafka offset commit failed")
            except (KafkaException, BufferError, RetryableScoringError):
                self.metrics.messages.labels("failure").inc()
                raise
            self.metrics.messages.labels(outcome).inc()
            self.metrics.last_commit.set(time())

    def _route(self, message: Message) -> str:
        raw = message.value()
        if not raw or len(raw) > MAX_EVENT_BYTES:
            return self._dead_letter(message, "invalid_message_size")
        try:
            event = Transaction.model_validate_json(raw)
        except ValidationError:
            return self._dead_letter(message, "invalid_schema")
        if message.key() != event.account_id.encode():
            return self._dead_letter(message, "wrong_partition_key")
        try:
            deadline = monotonic() + 1.5
            with self.client.stream("POST", self.settings.scorer_url, content=raw) as response:
                if response.status_code in (409, 422):
                    return self._dead_letter(message, "rejected_by_scorer")
                response.raise_for_status()
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise RetryableScoringError("Unexpected scoring response encoding")
                body = bytearray()
                for chunk in response.iter_raw():
                    if len(body) + len(chunk) > MAX_EVENT_BYTES or monotonic() > deadline:
                        raise RetryableScoringError("Scoring response exceeded size or time limit")
                    body.extend(chunk)
                decision = Decision.model_validate_json(body)
        except (httpx.HTTPError, ValidationError) as error:
            raise RetryableScoringError("Scoring request failed") from error
        if decision.transaction_id != event.transaction_id or decision.region != event.region:
            raise RetryableScoringError("Scorer returned a different transaction identity")
        self._publish(
            self.settings.decisions_topic,
            f"{event.region}:{event.account_id}:{event.transaction_id}".encode(),
            decision.model_dump_json(exclude={"duplicate"}).encode(),
        )
        self.metrics.event_age.observe(max(0, time() - event.occurred_at_ms / 1000))
        return "decision"

    def _dead_letter(self, message: Message, reason: str) -> str:
        source = {
            "topic": message.topic(),
            "partition": message.partition(),
            "offset": message.offset(),
            "reason": reason,
        }
        source_key = f"{message.topic()}:{message.partition()}:{message.offset()}".encode()
        self._publish(self.settings.dlq_topic, source_key, json.dumps(source).encode())
        return "dead_letter"

    def _publish(self, topic: str, key: bytes, value: bytes) -> None:
        delivery: list[KafkaError | None] = []

        def delivered(error: KafkaError | None, _message: Message) -> None:
            delivery.append(error)

        self.producer.produce(topic, key=key, value=value, on_delivery=delivered)
        if self.producer.flush(5) or delivery != [None]:
            raise RetryableScoringError("Kafka delivery unconfirmed")


def consume(stop: Event, settings: StreamSettings, metrics: StreamMetrics) -> None:
    config = kafka_config()
    consumer = Consumer(
        {
            **config,
            "group.id": settings.consumer_group,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
            "enable.auto.offset.store": False,
            "allow.auto.create.topics": False,
        }
    )
    headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
    if settings.token:
        headers["Authorization"] = f"Bearer {settings.token}"
    try:
        producer = Producer(
            {
                **config,
                "enable.idempotence": True,
                "acks": "all",
                "delivery.timeout.ms": 4500,
            }
        )
        with httpx.Client(timeout=0.75, headers=headers, trust_env=False) as client:
            processor = StreamProcessor(settings, client, consumer, producer, metrics)
            consumer.subscribe([settings.input_topic])
            while not stop.is_set():
                message = consumer.poll(0.25)
                if message is None:
                    continue
                if error := message.error():
                    if error.code() in (KafkaError._PARTITION_EOF, KafkaError._TIMED_OUT):
                        continue
                    raise KafkaException(error)
                processor.handle(message)
    finally:
        consumer.close()


def main(run: Callable[[Event, StreamSettings, StreamMetrics], None] = consume) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    stop = Event()

    def request_stop(_signum: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    metrics = StreamMetrics()
    server, thread = start_http_server(
        int(os.getenv("FRAUD_STREAM_METRICS_PORT", "9100")),
        registry=metrics.registry,
    )
    try:
        run(stop, StreamSettings.from_env(), metrics)
    except (KafkaException, BufferError, RetryableScoringError):
        LOGGER.error("Stream stopped with an uncommitted record or broker error")
        raise SystemExit(1) from None
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    main()
