# syntax=docker/dockerfile:1
FROM prom/prometheus:v3.9.1
COPY --chmod=0444 prometheus.yml fraud-alerts.yml fraud-alerts.test.yml /etc/prometheus/
