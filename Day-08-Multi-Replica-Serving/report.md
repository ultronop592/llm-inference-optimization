# Day 08 — Multi-Replica LLM Serving & Failover Experiment

This document records the architecture, experimental scenarios, and observed routing/failover results for **Day 08: Multi-Replica LLM Serving** (`Day-08-Multi-Replica-Serving`).

---

## 1. Architecture & Environment

* **Runtime:** Python `3.13.18`, `fastapi`, `uvicorn`, `httpx`, `requests`, `pandas`
* **Gateway (`gateway-1` on `127.0.0.1:8000`):**
  * Polls worker `/health/ready` endpoints (`1.5 s` timeout) before routing each `POST /generate` request.
  * Dispatches requests using `asyncio.Lock`-protected round-robin across healthy workers (`10.0 s` request timeout; returns `503` if no healthy workers are available).
  * Exposes `/health`, `/workers`, and `/metrics`.
* **Inference Workers (`worker-1` on `:8001`, `worker-2` on `:8002`):**
  * FastAPI + `uvicorn` replicas simulating inference work with `PROCESSING_DELAY=0.15` seconds (`150 ms`).
  * Expose `/health/live`, `/health/ready`, `/generate`, and `/metrics`.

---

## 2. Routing & Failover Results

![Multi-Replica Gateway Routing & Failover](benchmarks/images/replica_failover_routing.png)

### 2.1 Scenario Comparison Summary

| Phase | Scenario | Total Requests | `worker-1` Routed | `worker-2` Routed | `worker-1` Status | `worker-2` Status |
| :---: | :--- | ---: | ---: | ---: | :--- | :--- |
| 1 | Both workers healthy | 10 | 5 | 5 | `healthy` | `healthy` |
| 2 | `worker-2` terminated | 10 | 10 | 0 | `healthy` | `unhealthy` |
| 3 | `worker-2` recovered | 10 | 5 | 5 | `healthy` | `healthy` |
| 4 | Full teardown → `gateway` + `worker-2` restarted (`worker-1` down) | 10 | 0 | 10 | `unhealthy` | `healthy` |
| 5 | `worker-1` recovered (final verification) | 20 | 10 | 10 | `healthy` | `healthy` |

### 2.2 Per-Request Latency (Phase 1 — Healthy Round-Robin)

| Request # | Selected Worker | Processing Time (ms) |
| ---: | :--- | ---: |
| 1 | `worker-1` | 151.41 |
| 2 | `worker-2` | 150.33 |
| 3 | `worker-1` | 150.13 |
| 4 | `worker-2` | 150.13 |
| 5 | `worker-1` | 150.13 |
| 6 | `worker-2` | 150.09 |
| 7 | `worker-1` | 150.11 |
| 8 | `worker-2` | 150.12 |
| 9 | `worker-1` | 150.08 |
| 10 | `worker-2` | 150.10 |

During `worker-2` failure (Phase 2), all 10 requests routed to `worker-1` with processing times between `150.09 ms` and `150.14 ms` (`0` failed requests).

---

## 3. Key Findings

1. **Zero-Drop Failover:** Terminating `worker-2` (`Return code: -15`) immediately caused `/health/ready` checks to exclude it, seamlessly shifting 100% of traffic (`10/10` requests) to `worker-1`.
2. **Automatic Recovery Rebalancing:** Restarting either `worker-2` (Phase 3) or `worker-1` (Phase 5) restored exact 50/50 round-robin distribution (`5/5` on 10 requests, `10/10` on 20 requests) without restarting the gateway.
3. **Simulated Scope:** Workers use a fixed `0.15 s` sleep (`PROCESSING_DELAY`) to model inference execution; real multi-replica GPU serving would add model weight memory isolation and request queueing/batching.
