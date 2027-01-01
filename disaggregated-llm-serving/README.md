# disaggregated-llm-serving

Simulation of disaggregated LLM inference serving with prefill/decode separation, KV-cache management, admission control, prefix caching, and independent worker scaling.

---

## Architecture & Request Lifecycle

![Disaggregated LLM Serving Architecture](diagrams/architecture.png)

![Request Lifecycle](diagrams/request_lifecycle.png)

---

## Repository Structure

```text
disaggregated-llm-serving/
├── notebooks/
│   └── day11_experiments.ipynb
├── src/
│   ├── kv_cache.py
│   ├── scheduler.py
│   ├── admission_control.py
│   ├── prefix_cache.py
│   └── simulation.py
├── diagrams/
│   ├── architecture.png
│   └── request_lifecycle.png
├── results/
│   ├── latency_comparison.csv
│   ├── scaling_results.csv
│   └── charts/
│       ├── colocated_vs_disaggregated.png
│       ├── bandwidth_impact.png
│       ├── worker_scaling.png
│       └── admission_capacity.png
├── README.md
└── requirements.txt
```

| Module / File | Description |
| :--- | :--- |
| [src/kv_cache.py](src/kv_cache.py) | KV-cache memory & transfer math (`2 * layers * tokens * kv_heads * head_dim * bytes`), `KVBlockManager`, `DynamicKVManager`, and internal fragmentation analysis. |
| [src/admission_control.py](src/admission_control.py) | Memory-aware admission controller and KV capacity sweep (`2–72 GiB`). |
| [src/prefix_cache.py](src/prefix_cache.py) | Shared document prefix cache simulation and reusable-prefix workload definitions. |
| [src/scheduler.py](src/scheduler.py) | Cache-aware disaggregated scheduler combining admission control, prefix reuse, and KV transfer. |
| [src/simulation.py](src/simulation.py) | End-to-end runner comparing colocated vs. disaggregated serving and exporting `results/*.csv`. |
| [notebooks/day11_experiments.ipynb](notebooks/day11_experiments.ipynb) | Original 44-cell Google Colab notebook with all interactive experiments and plots. |

---

## Benchmark Results

### 1. Colocated vs. Disaggregated Serving ([results/latency_comparison.csv](results/latency_comparison.csv))

![Colocated vs Disaggregated](results/charts/colocated_vs_disaggregated.png)

| Architecture | Average Latency (s) | Maximum Latency (s) | P95 Latency (s) |
| :--- | ---: | ---: | ---: |
| Colocated (`2` workers) | 35.925 | 68.150 | 60.222 |
| Disaggregated (`2P + 2D`, `100 Gbps`) | **30.598** (**-14.83%**) | **57.712** | **51.603** |

### 2. Independent Worker Scaling Matrix ([results/scaling_results.csv](results/scaling_results.csv))

| Worker Scaling | Bandwidth Impact |
| :---: | :---: |
| ![Worker Scaling](results/charts/worker_scaling.png) | ![Bandwidth Impact](results/charts/bandwidth_impact.png) |

| Prefill Workers | Decode Workers | Average Latency (s) | Maximum Latency (s) | P95 Latency (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 57.087 | 97.712 | 88.962 |
| 2 | 2 | 30.598 | 57.712 | 51.603 |
| 4 | 2 | 30.598 | 57.712 | 51.603 |
| 2 | 4 | 20.481 | 41.607 | 37.634 |
| 4 | 4 | 18.474 | 37.712 | 35.103 |
| 8 | 4 | 18.474 | 37.712 | 35.103 |
| 4 | 8 | 14.964 | 30.257 | 29.698 |
| 8 | 8 | **14.277** | **30.257** | **28.561** |

*Because decoding is the bottleneck on this mixed workload, scaling **Decode Workers** (`2P+2D → 2P+4D`: `30.598 s → 20.481 s`) yields far larger latency gains than scaling Prefill Workers (`2P+2D → 4P+2D`: unchanged at `30.598 s`).*

### 3. Memory-Aware Admission Control (`100` Incoming Requests)

![Admission Control Capacity](results/charts/admission_capacity.png)

| KV Capacity (GiB) | Accepted | Rejected | Acceptance Rate |
| ---: | ---: | ---: | ---: |
| 2 | 4 | 96 | 4.0% |
| 4 | 12 | 88 | 12.0% |
| 8 | 24 | 76 | 24.0% |
| 16 | 49 | 51 | 49.0% |
| 32 | 81 | 19 | 81.0% |
| 72 | 100 | 0 | **100.0%** |

### 4. Prefix Caching & Cache-Aware Scheduler (`12` Requests, `3` Shared Prefixes)

| Configuration | Accepted | Rejected | Cache Hits | Avg Latency (s) | Max Latency (s) | Total Prefill Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Without Cache | 12 | 0 | 0 | 20.981 | 44.547 | 29.85 |
| With Cache | 12 | 0 | **9** | **20.696** (-1.36%) | 44.547 | **11.85** (**-60.30%**) |

---

## Quick Start

```bash
cd disaggregated-llm-serving
pip install -r requirements.txt
python src/simulation.py
```

Running `src/simulation.py` regenerates `results/latency_comparison.csv` and `results/scaling_results.csv` and prints the full summary tables.
