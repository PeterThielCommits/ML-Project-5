# Global Real-Time Fraud Detection

A regional payment-risk scoring system for **ML Project 5**. It combines point-in-time account features, Kafka ingestion, an online champion, an independent shadow candidate, and Prometheus monitoring. Kubernetes manifests supply CPU-based autoscaling for both scoring services and deployment overlays for Kazakhstan, Europe, Asia-Pacific, and North America.

```mermaid
flowchart LR
    Payments[Payment events] --> Kafka[Regional Kafka input]
    Payments -->|Synchronous scoring| Score[Champion API]
    Kafka --> Worker[Ingestion worker]
    Worker --> Score
    Score <--> Redis[(Regional Redis)]
    Score -.->|Bounded asynchronous copy| Shadow[Shadow API]
    Worker --> Decisions[Decision topic]
    Worker --> DeadLetter[Dead-letter topic]
    Score --> Prometheus[Prometheus]
    Shadow --> Prometheus
    Worker --> Prometheus
```

## Run locally

Requires Docker with the Compose plugin. The `trainer` creates the two synthetic artifacts. Start the stack and run the end-to-end smoke check.

```sh
docker compose up -d --build
docker compose exec -T worker python - < deployment/smoke.py
```

The champion listens on `127.0.0.1:18080` and serves OpenAPI at `/docs`. Prometheus listens on `127.0.0.1:19090`. The example submits a fictional payment with a current event timestamp and unique account and transaction IDs.

```sh
python - <<'PY' | curl -fsS http://127.0.0.1:18080/v1/score \
  -H 'Authorization: Bearer local-score-token' \
  -H 'Content-Type: application/json' --data-binary @-
import json
import time
from uuid import uuid4

print(json.dumps({
    "transaction_id": uuid4().hex,
    "account_id": uuid4().hex,
    "occurred_at_ms": time.time_ns() // 1_000_000,
    "region": "kz",
    "amount_usd_minor": 1600,
    "currency": "KZT",
    "merchant_category": "5411",
    "cross_border": False,
}))
PY
```

A model result includes an `allow` or `review` recommendation, a score, and the model version. Stale or late transactions and full account histories produce a review recommendation before model inference. The HTTP endpoint returns a retryable error when Redis is unavailable. Payment authorization remains the responsibility of the downstream risk policy.

## Delivery semantics

Input Kafka records use the opaque account ID as the partition key. The worker writes the decision or a metadata-only dead-letter record and waits for broker acknowledgement before committing the input offset. After a failure between those steps, Kafka can replay the input. Decision consumers deduplicate on the UTF-8 `region:account_id:transaction_id` output key. Redis retains the first decision for 24 hours, so a retry within that horizon preserves the score and model version through a champion rollout.

Route each account to one home region. Five-minute and one-hour windows use previously processed account events, with ties ordered by arrival. Redis persists the feature snapshot atomically before the model runs and commits the first decision in a second atomic operation. The candidate receives the champion's exact feature vector without account or transaction IDs. Candidate failures and queue saturation are tracked separately from champion decisions.

## Research and verification

On 12,000 seeded synthetic transactions, the boosted candidate reached 0.3613 held-out average precision versus 0.3477 for logistic regression. The candidate reduced review load from 27.12% to 14.79%, while recall fell from 71.52% to 68.87%. The confidence interval for the AP difference includes zero, so the result supports shadow evaluation only. The Kazakhstan test slice is synthetic. [Research protocol and results](docs/research.md)

The local HTTP benchmark measured 44.4 ms p95 at eight concurrent clients and 631.5 ms at 32. [Benchmark methodology and machine-readable results](docs/performance.md)

```sh
uv sync --locked --group research
uv run --no-sync ruff check .
uv run --no-sync pytest --cov=fraud_detection
uv run --frozen --group research python -m fraud_detection.train \
  --output-dir artifacts --events 12000 --seed 42
```

Set `FRAUD_TEST_REDIS_URL` to a dedicated Redis instance to include the real-store tests. Publication and deployment use the [operating runbook](docs/runbook.md). See the [system design](docs/design.md) for performance objectives, assumptions, and release gates.
