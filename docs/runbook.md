# Deployment and operations

## Local stack

Start Kafka, Redis, training, both scoring services, the stream worker, and Prometheus from a clean checkout with Docker and the Compose plugin.

```sh
docker compose up -d --build
docker compose ps -a
docker compose exec -T worker python - < deployment/smoke.py
```

The smoke check submits authenticated and unauthenticated HTTP requests, retries one scored event, checks the decision and dead-letter topics, and waits for a shadow comparison. The configured training job builds synthetic demonstration artifacts into a shared volume. The local scorer and Prometheus bind to `127.0.0.1` on ports `18080` and `19090`. Redis and Kafka listen on loopback ports `16379` and `19092`. Override individual bindings with `FRAUD_LOCAL_API_PORT`, `FRAUD_LOCAL_PROMETHEUS_PORT`, `FRAUD_LOCAL_REDIS_PORT`, or `FRAUD_LOCAL_KAFKA_PORT` if needed. The tokens in `compose.yaml` are public demonstration credentials.

```sh
curl -fsS http://127.0.0.1:18080/readyz
curl -fsS http://127.0.0.1:18080/metrics
docker compose logs --tail 100 worker champion shadow
docker compose down
```

For a build behind a private certificate authority, pass the trusted CA bundle as a BuildKit secret. The build uses the bundle during dependency download and keeps it out of the runtime image. Start Compose with `--no-build` after creating both images.

```sh
docker build --target serving --secret id=build_ca,src=/path/to/ca-bundle.pem \
  -t fraud-detection-serving:local .
docker build --target trainer --secret id=build_ca,src=/path/to/ca-bundle.pem \
  -t fraud-detection-trainer:local .
docker compose build prometheus
docker compose up -d --no-build
```

## Region deployment

The `deployment/kubernetes/{kz,eu,apac,na}` overlays configure Kazakhstan, Europe, Asia-Pacific, and North America. Each supplies a regional namespace, independently deployable champion and shadow services, and a two-replica Kafka consumer group. Both scoring deployments scale from CPU utilization using the Kubernetes Metrics API. The worker is sized against the regional topic partition count and consumer lag. When a GitOps controller manages the deployments, configure it to ignore HPA-owned replica counts.

Before rollout, provision the regional Kafka topics with a shared partition count, replication and retention appropriate for the region, consumer-group permissions, and a retry horizon shorter than the configured feature deduplication retention. Use account IDs as transaction topic keys. Deduplicate the decision stream by its UTF-8 `region:account_id:transaction_id` key when consuming after a replay. Redis preserves the first committed recommendation for 24 hours of processing time. Treat any replay beyond that horizon as reconciliation and protect previously applied payment actions at the downstream consumer. Keep each account's processing and Redis state in its home region. Manage Kafka lag independently through the cloud broker or a Kafka exporter. Provision regional Redis with TLS, suitable persistence and memory headroom, and a no-eviction policy. Size retention and service limits from staged load measurements.

Build the runtime image and package reviewed model directories into separate release images. The runtime image also serves the worker. Pin approved image digests in each active overlay’s `images` entries. The regional namespaces, `FRAUD_REGION` settings, topics, and consumer groups are distinct. Use a staging cluster with access to the same managed service classes. Use synthetic artifacts for development and staging validation. Live acceptance requires authorized, representative evaluation data and payment risk sign-off.

```sh
docker build --target serving -t fraud-detection-serving:local .
docker build -f deployment/Dockerfile.models --build-arg MODEL_DIR=champion \
  -t fraud-detection-champion:release artifacts
docker build -f deployment/Dockerfile.models --build-arg MODEL_DIR=candidate \
  -t fraud-detection-shadow:release artifacts
for overlay in kz eu apac na monitoring; do
  kubectl kustomize "deployment/kubernetes/$overlay"
done
```

Provision these Kubernetes Secret keys via the regional secrets manager before rollout.

| Secret | Keys | Consumers |
| --- | --- | --- |
| `fraud-api-auth` | `score-token` | Champion and worker |
| `fraud-shadow-auth` | `shadow-token` | Champion and shadow |
| `fraud-feature-store` | `url` | Champion |
| `fraud-kafka` | `bootstrap-servers`, `sasl-mechanism`, `sasl-username`, `sasl-password` | Worker |

The broker connection defaults to `SASL_SSL` in the deployment. For private PKI, mount the trusted CA and provide its path through `FRAUD_KAFKA_SSL_CA_LOCATION`. Configure Redis TLS through its `rediss://` URL and the runtime's trust store. Use the platform's workload network controls to restrict champion and worker egress to their regional dependencies. Approve scoring clients with the `fraud-detection.io/scoring-client=true` namespace label and monitoring clients with `fraud-detection.io/monitoring=true`. Restrict label management to trusted namespace administrators. Expose the champion through the platform's authenticated private gateway where needed. Keep the shadow service accessible to the champion and to authorized metrics scrapers. Service-to-service TLS can be provided by the platform's workload network.

Apply the regional overlay after confirming the active cluster context and namespace. Wait for readiness and inspect replica requests against HPA status before offering traffic. The monitoring overlay expects Prometheus Operator with `PodMonitor` and `PrometheusRule` discovery in `fraud-monitoring`. The PodMonitors select the four regional namespaces present on that cluster. Configure the platform's Alertmanager routes to the on-call rotation. Local Prometheus runs the same rule expressions.

## Shadow rollout and rollback

1. Record the current champion image digest, model version, operating threshold, latency, review rate, and alert state.
2. Deploy the candidate digest to `fraud-shadow`. Check readiness, asynchronous comparison coverage, timeouts, drop rate, decision disagreement, and score movement by traffic interval. The shadow receives the champion's feature vector and cannot act on payments.
3. Join outcomes to the evaluation stream once labels mature. Review average precision, calibration, region and amount slices, and the loss and review budgets in the research plan. Check latency under target load and obtain sign-off before changing the champion digest.
4. Roll forward with the approved image and confirm the champion reports the expected model version. Retain prior images and approved artifact metadata for the rollback window.
5. If latency, review rate, or delayed-label quality breaches its release gate, restore the previous champion digest in the region's release configuration. Wait for deployment readiness and verify model versions and metrics. Feature state and consumer offsets persist through model rollback. Treat any feature schema change as a separate deployment with a compatibility and replay plan.

| Signal | Operator action |
| --- | --- |
| Score latency p95 above 50 ms | Inspect Redis response time, CPU throttling, HPA events, and per-pod latency. Scale within the region's capacity and verify fresh scores. |
| PSI above 0.25 on a recent, populated feature window | Identify affected feature and model version. Audit schema and traffic changes, then assess mature labels before promotion or retraining. |
| Streaming failures or rising Kafka group lag | Check worker readiness, scorer response codes, broker authentication and quorum, topic partitions, and output and dead-letter acknowledgements. Scale workers within the partition count after saturation evidence. |
| Worker metrics unavailable | Check worker deployments, restart counts, and Kubernetes service discovery. Confirm Prometheus can reach the metrics port and validate consumer progress in the broker. |
| Shadow error or drop share above 5% | Confirm shadow readiness and service reachability, then inspect candidate latency and champion queue pressure. Replace or scale the candidate while preserving champion service. |

During a region outage, the upstream risk policy owns review handling or alternate routing. Preserve account affinity and ensure consistent regional feature state before moving ownership. Validate broker replay, identifier deduplication, backup restoration, and HPA behavior in staging before enabling automatic failover.
