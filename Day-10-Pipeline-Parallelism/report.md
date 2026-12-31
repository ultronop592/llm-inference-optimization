# Day 10 — Pipeline Parallelism Simulation Report

This document records the scheduling algorithm, Gantt visualizations, and GPU utilization analysis for **Day 10: Pipeline Parallelism** (`Day-10-Pipeline-Parallelism`).

---

## 1. Setup & Scheduling Algorithm

* **Stages (`NUM_STAGES`):** `4` (`GPU 0`–`GPU 3`)
* **Micro-batches (`NUM_MICROBATCHES`):** `4` (`MB1`–`MB4`)
* **Dependency rule:** Each `(stage, batch)` slot starts at `max(stage_available[stage], batch_ready[batch])` and finishes at `start + stage_times[stage]`.
* **Scenarios evaluated:**
  * **Balanced (notebook output):** `stage_times = [10, 10, 10, 10]` ms
  * **Imbalanced (Stage 2 bottleneck, Cell 10 config executed via `benchmarks/simulate_imbalanced.py`):** `stage_times = [10, 10, 25, 10]` ms

---

## 2. Gantt Charts & Utilization Comparison

### 2.1 Balanced Pipeline Schedule (`[10, 10, 10, 10]` ms → Total `70 ms`)

![Balanced Pipeline Gantt](benchmarks/images/pipeline_gantt_balanced.png)

### 2.2 Imbalanced Pipeline Schedule (`[10, 10, 25, 10]` ms → Total `130 ms`)

![Imbalanced Pipeline Gantt](benchmarks/images/pipeline_gantt_imbalanced.png)

### 2.3 GPU Utilization Comparison

![Pipeline Utilization Comparison](benchmarks/images/pipeline_utilization_comparison.png)

---

## 3. Schedule & Metrics Tables

### 3.1 Balanced Schedule (`[10, 10, 10, 10]` ms)

| Stage | MB1 | MB2 | MB3 | MB4 | Busy (ms) | Idle / Bubble (ms) | Total (ms) | Utilization |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `GPU 0` | `0–10 ms` | `10–20 ms` | `20–30 ms` | `30–40 ms` | 40 | 30 | 70 | **57.14%** |
| `GPU 1` | `10–20 ms` | `20–30 ms` | `30–40 ms` | `40–50 ms` | 40 | 30 | 70 | **57.14%** |
| `GPU 2` | `20–30 ms` | `30–40 ms` | `40–50 ms` | `50–60 ms` | 40 | 30 | 70 | **57.14%** |
| `GPU 3` | `30–40 ms` | `40–50 ms` | `50–60 ms` | `60–70 ms` | 40 | 30 | 70 | **57.14%** |

### 3.2 Balanced vs. Imbalanced Summary ([pipeline_metrics.csv](benchmarks/pipeline_metrics.csv))

| Scenario | Stage | Stage Time (ms) | Busy (ms) | Idle (ms) | Total Time (ms) | Utilization |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `balanced` | `GPU 0` | 10 | 40 | 30 | 70 | 57.14% |
| `balanced` | `GPU 1` | 10 | 40 | 30 | 70 | 57.14% |
| `balanced` | `GPU 2` | 10 | 40 | 30 | 70 | 57.14% |
| `balanced` | `GPU 3` | 10 | 40 | 30 | 70 | 57.14% |
| `imbalanced` | `GPU 0` | 10 | 40 | 90 | 130 | 30.77% |
| `imbalanced` | `GPU 1` | 10 | 40 | 90 | 130 | 30.77% |
| `imbalanced` | `GPU 2` *(bottleneck)* | 25 | 100 | 30 | 130 | 76.92% |
| `imbalanced` | `GPU 3` | 10 | 40 | 90 | 130 | 30.77% |

---

## 4. Key Findings

1. **Intrinsic Pipeline Bubbles:** Even with perfectly balanced `10 ms` stages across `4` GPUs and `4` micro-batches, startup/drain bubbles leave every GPU idle for `30 / 70 ms` (`57.14%` utilization).
2. **Stage Bottleneck Amplification:** Increasing just one stage (`GPU 2`: `10 → 25 ms`, `+15 ms`) raises total end-to-end execution from `70 ms` to **`130 ms` (`+85.7%`)** because every micro-batch stalls behind Stage 2.
3. **Utilization Collapse on Non-Bottleneck Stages:** In the imbalanced schedule, `GPU 0`, `GPU 1`, and `GPU 3` drop from `57.14%` to **`30.77%`** utilization (`90 ms` idle each), demonstrating why balanced layer partitioning across pipeline stages is critical.
