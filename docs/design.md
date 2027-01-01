# Design and acceptance criteria

The decision owner is the payment risk team. The service returns `allow` or `review` recommendations for individual payment attempts. A downstream policy owns the final payment authorization. Late events and unavailable feature state must never silently become ordinary low-risk scores. Serving latency, stream lag, review capacity, and alert volume are separate operating constraints.

## Data and model

- Route each opaque account to one home region and partition the input topic by account ID. The regional scorer uses a shared Redis ledger so API replicas agree on the point-in-time windows. Event history is based on processing order for equal event timestamps. Feature windows exclude the current transaction.
- Upstream provides event-time conversion to USD cents. Original currency is bounded metadata for evaluation. The scorer accepts no PAN, customer names, or raw identity attributes.
- Insufficient evidence follows a review path. Reject conflicting event identifiers and send malformed stream entries to a limited-metadata dead-letter topic. Publish decisions to Kafka keyed by the full regional account and transaction identity. The consumer must account for stream replay beyond the regional ledger’s retention window.
- Compare regularized logistic regression with a shallow boosted-tree candidate. Assess whether short-term velocity improves ranking and whether the candidate preserves calibration and review economics under drift. Use chronological splits, label availability cutoffs, and held-out regional slices. Tune thresholds on validation, then lock them for final evaluation.
- Local results use explicitly synthetic transactions with delayed labels and a Kazakhstan segment. Local results do not establish expected performance or fraud incidence in Kazakhstan. External data needs a documented source, permission, and a point-in-time schema.

## Serving and rollout

- A new online decision uses two Redis round trips, one for the immutable feature snapshot and one to commit the first decision. Exact retries reuse the saved decision in one round trip. Kafka workers wait for broker acknowledgement before advancing offsets. Redis failures return a retryable response, and late events go to review.
- Send the exact champion feature vector to a separate shadow service via a bounded asynchronous queue. Log paired aggregate statistics. Shadow timeouts, queue saturation, and candidate errors must not modify the champion decision.
- Export Prometheus histograms for latency and metrics for fallback, stream delivery, shadow coverage, and feature drift. The regional deployment includes low-cardinality alert rules and autoscaling for the API and candidate. Measure scaling and failover against regional infrastructure before launch.
- Initial service objectives for a staging load test are p95 score latency below 50 ms at the agreed per-region load, no unexplained loss of accepted events, and validated rollback to an immutable prior image or model. A local benchmark records machine, offered load, observed concurrency, and the measured distribution.

## Delivery milestones

1. Repository audit, interface and study design.
2. Point-in-time feature parity, model comparison, and independently deployable regional services.
3. Integration, synthetic evidence, latency benchmark, alert and shadow verification.
4. Publish the verified branch and review request. Record measured results and unverified infrastructure conditions.
