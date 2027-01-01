# HTTP scoring benchmark

The test used one champion process, one shadow process, a dedicated Redis 7.4.7 container, and Kafka 4.1.1 on the same three-CPU Linux x86-64 machine. The local HTTP client used persistent connections. Each client owned one account and issued the next transaction after its previous request completed. The benchmark excluded 12 warmup requests per account. All measured responses contained an ordinary model decision.

| Concurrent clients | Requests | Scored/s | p50 | p95 | p99 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 2,000 | 289.3 | 25.497 ms | 44.443 ms | 77.129 ms |
| 32 | 3,000 | 150.0 | 120.048 ms | 631.473 ms | 1,013.950 ms |

The 8-client run met the initial 50 ms p95 objective. The single champion exceeded the objective at 32 clients on the shared host. Both rows are closed-loop measurements and include client scheduling. The benchmark does not measure maximum sustainable open-loop arrival rate, cross-region hops, HPA activation, or multi-replica performance. During the run, the PSI window filled and the shadow queue shed work. Regional release gates should check p95 alongside shadow comparison coverage and broker backlog on representative traffic.

Reproduce a local measurement after starting Compose. `--output` writes a JSON result suitable for comparison.

```sh
FRAUD_API_TOKEN=local-score-token uv run --frozen python benchmarks/http_latency.py \
  --requests 2000 --concurrency 8 --output artifacts/latency-c8.json
```

[8-client result](../results/http-latency-c8.json) · [32-client result](../results/http-latency-c32.json)
