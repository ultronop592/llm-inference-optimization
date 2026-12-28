# Day 07 — Batch Inference Benchmarking: Eager vs. SDPA

This document records the complete experimental setup, methodology, and observed results for **Day 07: Batch Inference Benchmarking** (`Day-07-Batch-Inference-Benchmark`), evaluating **Eager** vs. **PyTorch SDPA** attention across simultaneous-arrival batch sizes (`1, 2, 4, 8`) and three workload profiles.

---

## 1. Environment & Workloads

| Component | Observed Specification |
| :--- | :--- |
| **Model** | `Qwen/Qwen2.5-1.5B-Instruct` |
| **GPU** | NVIDIA Tesla T4 (`sm_75`, Turing) |
| **Precision** | `torch.float16` (FP16) |
| **PyTorch** | `2.14.1+cu130` |
| **Transformers / HF Hub / Accelerate** | `4.57.6` / `0.36.0` / `1.16.0` |
| **Pandas / Datasets** | `2.2.3` / `5.0.1` |
| **Repetitions** | `3` runs per `(attention, workload, batch_size)` |
| **Batch Sizes** | `[1, 2, 4, 8]` |

### Workload Profiles

| Workload | Prompt Tokens | Output Tokens |
| :--- | ---: | ---: |
| `short` | 128 | 32 |
| `medium` | 1024 | 64 |
| `long` | 4096 | 128 |

* **Total Experiments:** `72` (`2` attention backends × `3` workloads × `4` batch sizes × `3` repetitions)
* **Successful:** `69`
* **Failed / OOM:** `3` (`eager` attention on `long` workload at `batch_size=8`)

---

## 2. Eager vs. SDPA Comparison (3-Run Medians)

### 2.1 Throughput & Latency Charts

| Short (128 → 32) | Medium (1024 → 64) | Long (4096 → 128) |
| :---: | :---: | :---: |
| ![Short Throughput](benchmarks/images/throughput_short.png) | ![Medium Throughput](benchmarks/images/throughput_medium.png) | ![Long Throughput](benchmarks/images/throughput_long.png) |
| ![Short Latency](benchmarks/images/latency_short.png) | ![Medium Latency](benchmarks/images/latency_medium.png) | ![Long Latency](benchmarks/images/latency_long.png) |

### 2.2 Peak GPU Memory Chart

![Peak GPU Memory Comparison](benchmarks/images/peak_memory_comparison.png)

### 2.3 Full Comparison Table (`eager` vs. `sdpa`)

| Workload | Batch Size | Eager E2E P50 (ms) | SDPA E2E P50 (ms) | E2E Improvement | Eager Output TPS | SDPA Output TPS | TPS Improvement | Eager Peak Mem (GB) | SDPA Peak Mem (GB) | Memory Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short` | 1 | 3839.65 | 1015.14 | +73.56% | 8.33 | 31.52 | +278.25% | 2.90 | 2.90 | 0.00% |
| `short` | 2 | 1408.59 | 1015.24 | +27.92% | 45.44 | 63.04 | +38.75% | 2.91 | 2.91 | -0.03% |
| `short` | 4 | 1422.11 | 1329.04 | +6.54% | 90.01 | 96.31 | +7.00% | 2.93 | 2.93 | -0.07% |
| `short` | 8 | 1810.02 | 1171.77 | +35.26% | 141.44 | 218.47 | +54.47% | 2.98 | 2.98 | -0.10% |
| `medium` | 1 | 2873.40 | 2164.39 | +24.67% | 22.27 | 29.57 | +32.76% | 3.02 | 2.98 | -1.65% |
| `medium` | 2 | 3097.60 | 2361.96 | +23.75% | 41.32 | 54.19 | +31.15% | 3.17 | 3.07 | -3.10% |
| `medium` | 4 | 4611.44 | 2784.40 | +39.62% | 55.51 | 91.94 | +65.62% | 3.45 | 3.25 | -5.80% |
| `medium` | 8 | 4719.73 | 3390.21 | +28.17% | 108.48 | 151.02 | +39.22% | 4.01 | 3.61 | -10.00% |
| `long` | 1 | 7445.74 | 5071.97 | +31.88% | 17.19 | 25.24 | +46.80% | 4.60 | 3.25 | -29.33% |
| `long` | 2 | 8708.66 | 5430.07 | +37.65% | 29.40 | 47.14 | +60.38% | 6.31 | 3.61 | -42.76% |
| `long` | 4 | 14560.82 | 7357.85 | +49.47% | 35.16 | 69.59 | +97.90% | 9.74 | 4.34 | -55.45% |
| `long` | 8 | **OOM** | 12412.49 | — | **OOM** | 82.50 | — | **OOM** | 5.79 | — |

### 2.4 TTFT & TPOT Breakdown (P50 Medians)

| Workload | Batch Size | Eager TTFT P50 (ms) | SDPA TTFT P50 (ms) | Eager TPOT P50 (ms) | SDPA TPOT P50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `short` | 1 | 93.21 | 35.03 | 120.11 | 31.58 |
| `short` | 2 | 46.39 | 36.28 | 43.94 | 31.62 |
| `short` | 4 | 72.12 | 68.43 | 43.55 | 40.66 |
| `short` | 8 | 160.17 | 153.25 | 53.17 | 32.83 |
| `medium` | 1 | 202.67 | 161.85 | 42.41 | 31.79 |
| `medium` | 2 | 421.18 | 337.88 | 42.39 | 32.04 |
| `medium` | 4 | 844.80 | 664.06 | 59.79 | 33.62 |
| `medium` | 8 | 1628.26 | 1291.79 | 49.37 | 32.86 |
| `long` | 1 | 1365.34 | 685.44 | 47.88 | 34.42 |
| `long` | 2 | 2752.62 | 1347.93 | 47.06 | 32.17 |
| `long` | 4 | 5952.83 | 2848.84 | 67.68 | 35.57 |
| `long` | 8 | **OOM** | 6231.17 | **OOM** | 48.75 |

---

## 3. Streamer Overhead Benchmark (`sdpa`, `batch_size=4`, `1024 → 64`)

| Mode | Median E2E (ms) | Mean E2E (ms) | Min E2E (ms) | Max E2E (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `streamer_off` | 2582.62 | 2711.27 | 2466.44 | 3084.75 |
| `streamer_on` | 2536.84 | 2744.25 | 2518.93 | 3176.98 |

`TimingStreamer` callback overhead is negligible (~`33 ms` difference in 3-run mean, within normal Colab GPU run-to-run variance).

---

## 4. Key Findings & Limitations

1. **SDPA Enables Higher Batch Concurrency on Long Contexts:** At `long` (`4096` prompt tokens), `eager` hits CUDA **OutOfMemoryError** at `batch_size=8` (after already reaching `9.74 GB` at `batch_size=4`), whereas `sdpa` completes `batch_size=8` at **`5.79 GB`** peak VRAM (`82.50 tok/s`).
2. **Throughput Scaling:** `sdpa` achieves up to **`218.47 tok/s`** (`short`, `batch_size=8`) and **`151.02 tok/s`** (`medium`, `batch_size=8`), delivering **+65.6% to +97.9%** higher output throughput than `eager` at `batch_size=4` on medium/long prompts.
3. **Limitations:** Local Hugging Face `model.generate()` benchmarks test simultaneous-arrival static batching (not continuous batching or HTTP concurrency); P95 values from `3` repetitions are preliminary.
