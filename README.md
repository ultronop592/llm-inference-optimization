# LLM Inference Optimization

A reproducible benchmarking, kernel-profiling, and memory-management study of LLM inference on **NVIDIA Tesla T4** GPUs and paged KV-cache simulation.

> **Scope:** This repository contains **Day 04** through **Day 12** (`Day-04-Attention-Optimization/` through `Day-12-GPU-Placement-Simulator/`) of the `llm-inference-optimization` series.

## Overview

* **Day 04 — Attention Optimization:** Benchmarks `Qwen/Qwen2.5-1.5B-Instruct` prompt-length scaling (`1024`, `4096`, `8192` tokens), compares `sdpa` vs. `eager` attention latency and peak VRAM, and profiles PyTorch SDPA kernel dispatch (`MATH` vs. `EFFICIENT_ATTENTION`) on Turing (`sm_75`).
* **Day 06 — KV Memory Allocator:** Implements and simulates a PagedAttention-style block-based `KVCacheAllocator` with reference-counted prefix caching, copy-on-write tail extension, capacity-exhaustion handling, and non-contiguous physical block reuse.
* **Day 07 — Batch Inference Benchmarking:** Runs a 72-experiment matrix (`eager` vs. `sdpa`, batch sizes `1, 2, 4, 8`, workloads `short`/`medium`/`long`) measuring TTFT, TPOT, E2E latency, throughput, peak VRAM, OOM boundaries, and `TimingStreamer` overhead.
* **Day 08 — Multi-Replica Serving:** Tests a FastAPI + `uvicorn` multi-replica serving setup (`gateway-1` on `:8000`, `worker-1` on `:8001`, `worker-2` on `:8002`) with `/health/ready` discovery, round-robin routing, worker failure failover, and automatic recovery rebalancing.
* **Day 09 — Tensor Parallelism:** Simulates 4-way column-parallel and row-parallel matmul sharding (`X (32, 4096) @ W (4096, 4096)`) and All-Reduce SUM on 1x Tesla T4, verifying numerical precision across FP16/FP32/FP64 and benchmarking single-GPU sharding overhead.
* **Day 10 — Pipeline Parallelism:** Simulates 4-stage × 4-micro-batch 1D pipeline scheduling, quantifying pipeline bubbles, Gantt timelines, and GPU utilization degradation under a Stage 2 bottleneck (`[10, 10, 10, 10]` ms vs. `[10, 10, 25, 10]` ms).
* **Day 11 — Disaggregated LLM Serving ([Day-11-Disaggregated-LLM-Serving/](Day-11-Disaggregated-LLM-Serving/)):** Modular simulation of prefill/decode separation, KV-cache network transfer, PagedAttention block managers, admission control, prefix caching, and independent worker pool scaling.
* **Day 12 — GPU Placement Simulator ([Day-12-GPU-Placement-Simulator/](Day-12-GPU-Placement-Simulator/)):** Simulates a 16-GPU × 80 GB cluster (`1,280 GB` VRAM) with `first_fit`/`best_fit`/`worst_fit`, priority scheduling, customer quotas, multi-GPU placement, resource release, and external VRAM fragmentation.

## Environment & Hardware

| Component | Specification |
| :--- | :--- |
| **Platform** | Google Colab GPU Runtime |
| **GPU** | NVIDIA Tesla T4 (`sm_75`, Turing) |
| **VRAM** | `14.56 GB` (`15,360 MiB` in `nvidia-smi`) |
| **NVIDIA Driver / CUDA** | `580.82.07` / CUDA `13.0` |
| **PyTorch** | `2.14.1+cu130` |
| **Model & Precision** | `Qwen/Qwen2.5-1.5B-Instruct` (`torch.float16`, `device_map="auto"`) |
| **Decoding Settings** | Greedy (`do_sample=False`), KV cache enabled (`use_cache=True`), `64` output tokens |

## Repository Structure

```text
llm-inference-optimization/
├── Day-04-Attention-Optimization/
│   ├── notebooks/
│   │   ├── LLM_Inference_Latency_benchmark.ipynb
│   │   └── llm_inference_latency_benchmark.py
│   ├── benchmarks/
│   │   ├── llm_latency_results.csv
│   │   └── images/
│   │       ├── prompt_scaling.png
│   │       ├── sdpa_vs_eager.png
│   │       └── kernel_microbenchmark.png
│   └── report.md
├── Day-06-KV-Memory-Allocator/
│   ├── notebooks/
│   │   ├── LLM_Inference_day_6_.ipynb
│   │   └── llm_inference_day_6_.py
│   ├── benchmarks/
│   │   └── images/
│   │       └── kv_allocator_lifecycle.png
│   └── report.md
├── Day-07-Batch-Inference-Benchmark/
│   ├── notebooks/
│   │   ├── LLM_INFERNCE_DAY_7.ipynb
│   │   └── llm_infernce_day_7.py
│   ├── benchmarks/
│   │   └── images/
│   │       ├── throughput_short.png
│   │       ├── throughput_medium.png
│   │       ├── throughput_long.png
│   │       ├── latency_short.png
│   │       ├── latency_medium.png
│   │       ├── latency_long.png
│   │       └── peak_memory_comparison.png
│   └── report.md
├── Day-08-Multi-Replica-Serving/
│   ├── notebooks/
│   │   ├── LLM_INFERENCE_DAY8_.ipynb
│   │   └── llm_inference_day8_.py
│   ├── benchmarks/
│   │   └── images/
│   │       └── replica_failover_routing.png
│   └── report.md
├── Day-09-Tensor-Parallelism/
│   ├── notebooks/
│   │   ├── LLM_INFERNCE_DAY_9.ipynb
│   │   └── llm_infernce_day_9.py
│   ├── benchmarks/
│   │   └── images/
│   │       └── tp_benchmark_and_precision.png
│   └── report.md
├── Day-10-Pipeline-Parallelism/
│   ├── notebooks/
│   │   ├── LLM_INFRENCE_DAY_10.ipynb
│   │   └── llm_infrence_day_10.py
│   ├── benchmarks/
│   │   ├── README.md
│   │   ├── simulate_imbalanced.py
│   │   ├── pipeline_metrics.csv
│   │   └── images/
│   │       ├── pipeline_gantt_balanced.png
│   │       ├── pipeline_gantt_imbalanced.png
│   │       └── pipeline_utilization_comparison.png
│   └── report.md
├── Day-11-Disaggregated-LLM-Serving/
│   ├── notebooks/
│   │   └── day11_experiments.ipynb
│   ├── src/
│   │   ├── kv_cache.py
│   │   ├── scheduler.py
│   │   ├── admission_control.py
│   │   ├── prefix_cache.py
│   │   └── simulation.py
│   ├── diagrams/
│   │   ├── architecture.png
│   │   └── request_lifecycle.png
│   ├── results/
│   │   ├── latency_comparison.csv
│   │   ├── scaling_results.csv
│   │   └── charts/
│   ├── README.md
│   └── requirements.txt
├── Day-12-GPU-Placement-Simulator/
│   ├── notebooks/
│   │   └── LLM_INFERENCE_DAY_12_.ipynb
│   ├── src/
│   │   ├── cluster.py
│   │   ├── placement.py
│   │   ├── scheduler.py
│   │   └── simulation.py
│   ├── results/
│   │   ├── algorithm_comparison.csv
│   │   ├── allocation_log.csv
│   │   └── charts/
│   ├── README.md
│   └── requirements.txt
├── README.md
├── requirements.txt
└── .gitignore
```

| Path | Description |
| :--- | :--- |
| [Day-04-Attention-Optimization/notebooks/LLM_Inference_Latency_benchmark.ipynb](Day-04-Attention-Optimization/notebooks/LLM_Inference_Latency_benchmark.ipynb) | Day 04 Colab notebook with full code, outputs, and profiling tables. |
| [Day-04-Attention-Optimization/notebooks/llm_inference_latency_benchmark.py](Day-04-Attention-Optimization/notebooks/llm_inference_latency_benchmark.py) | Exported Python script version of the Day 04 notebook. |
| [Day-04-Attention-Optimization/benchmarks/llm_latency_results.csv](Day-04-Attention-Optimization/benchmarks/llm_latency_results.csv) | Raw per-run benchmark results for `sdpa` across 1024, 4096, and 8192 prompt tokens. |
| [Day-04-Attention-Optimization/benchmarks/images/](Day-04-Attention-Optimization/benchmarks/images/) | Day 04 charts (`prompt_scaling.png`, `sdpa_vs_eager.png`, `kernel_microbenchmark.png`). |
| [Day-04-Attention-Optimization/report.md](Day-04-Attention-Optimization/report.md) | Day 04 methodology, hardware specs, observed metrics, and technical findings. |
| [Day-06-KV-Memory-Allocator/notebooks/LLM_Inference_day_6_.ipynb](Day-06-KV-Memory-Allocator/notebooks/LLM_Inference_day_6_.ipynb) | Day 06 Colab notebook implementing `KVCacheAllocator` and simulation trace. |
| [Day-06-KV-Memory-Allocator/notebooks/llm_inference_day_6_.py](Day-06-KV-Memory-Allocator/notebooks/llm_inference_day_6_.py) | Exported Python script version of the Day 06 notebook. |
| [Day-06-KV-Memory-Allocator/benchmarks/images/kv_allocator_lifecycle.png](Day-06-KV-Memory-Allocator/benchmarks/images/kv_allocator_lifecycle.png) | Day 06 physical block utilization & prefix-sharing lifecycle chart. |
| [Day-06-KV-Memory-Allocator/report.md](Day-06-KV-Memory-Allocator/report.md) | Day 06 KV cache allocator architecture and full simulation trace report. |
| [Day-07-Batch-Inference-Benchmark/notebooks/LLM_INFERNCE_DAY_7.ipynb](Day-07-Batch-Inference-Benchmark/notebooks/LLM_INFERNCE_DAY_7.ipynb) | Day 07 Colab notebook with 72-run batch benchmark & plots. |
| [Day-07-Batch-Inference-Benchmark/notebooks/llm_infernce_day_7.py](Day-07-Batch-Inference-Benchmark/notebooks/llm_infernce_day_7.py) | Exported Python script version of the Day 07 notebook. |
| [Day-07-Batch-Inference-Benchmark/benchmarks/images/](Day-07-Batch-Inference-Benchmark/benchmarks/images/) | Day 07 throughput, latency, and peak VRAM comparison charts. |
| [Day-07-Batch-Inference-Benchmark/report.md](Day-07-Batch-Inference-Benchmark/report.md) | Day 07 batch benchmarking methodology, full comparison tables, and OOM analysis. |
| [Day-08-Multi-Replica-Serving/notebooks/LLM_INFERENCE_DAY8_.ipynb](Day-08-Multi-Replica-Serving/notebooks/LLM_INFERENCE_DAY8_.ipynb) | Day 08 Colab notebook implementing FastAPI gateway, 2 workers, and failover tests. |
| [Day-08-Multi-Replica-Serving/notebooks/llm_inference_day8_.py](Day-08-Multi-Replica-Serving/notebooks/llm_inference_day8_.py) | Exported Python script version of the Day 08 notebook. |
| [Day-08-Multi-Replica-Serving/benchmarks/images/replica_failover_routing.png](Day-08-Multi-Replica-Serving/benchmarks/images/replica_failover_routing.png) | Day 08 multi-replica routing & failover distribution chart. |
| [Day-08-Multi-Replica-Serving/report.md](Day-08-Multi-Replica-Serving/report.md) | Day 08 multi-replica serving architecture and failover test report. |
| [Day-09-Tensor-Parallelism/notebooks/LLM_INFERNCE_DAY_9.ipynb](Day-09-Tensor-Parallelism/notebooks/LLM_INFERNCE_DAY_9.ipynb) | Day 09 Colab notebook simulating 4-way column/row tensor parallelism on 1x T4. |
| [Day-09-Tensor-Parallelism/notebooks/llm_infernce_day_9.py](Day-09-Tensor-Parallelism/notebooks/llm_infernce_day_9.py) | Exported Python script version of the Day 09 notebook. |
| [Day-09-Tensor-Parallelism/benchmarks/images/tp_benchmark_and_precision.png](Day-09-Tensor-Parallelism/benchmarks/images/tp_benchmark_and_precision.png) | Day 09 single-GPU TP latency and numerical precision chart. |
| [Day-09-Tensor-Parallelism/report.md](Day-09-Tensor-Parallelism/report.md) | Day 09 tensor parallelism precision checks and microbenchmark report. |
| [Day-10-Pipeline-Parallelism/notebooks/LLM_INFRENCE_DAY_10.ipynb](Day-10-Pipeline-Parallelism/notebooks/LLM_INFRENCE_DAY_10.ipynb) | Day 10 Colab notebook simulating 4-stage × 4-micro-batch pipeline parallelism. |
| [Day-10-Pipeline-Parallelism/notebooks/llm_infrence_day_10.py](Day-10-Pipeline-Parallelism/notebooks/llm_infrence_day_10.py) | Exported Python script version of the Day 10 notebook. |
| [Day-10-Pipeline-Parallelism/benchmarks/simulate_imbalanced.py](Day-10-Pipeline-Parallelism/benchmarks/simulate_imbalanced.py) | Script comparing balanced vs. imbalanced stage schedules and generating CSV/charts. |
| [Day-10-Pipeline-Parallelism/benchmarks/pipeline_metrics.csv](Day-10-Pipeline-Parallelism/benchmarks/pipeline_metrics.csv) | Per-stage busy time, bubble time, total time, and utilization % results. |
| [Day-10-Pipeline-Parallelism/report.md](Day-10-Pipeline-Parallelism/report.md) | Day 10 pipeline scheduling, Gantt timelines, and bottleneck analysis report. |
| [Day-11-Disaggregated-LLM-Serving/README.md](Day-11-Disaggregated-LLM-Serving/README.md) | Day 11 modular disaggregated serving simulator documentation & benchmark tables. |
| [Day-11-Disaggregated-LLM-Serving/src/](Day-11-Disaggregated-LLM-Serving/src/) | Python modules: `kv_cache.py`, `scheduler.py`, `admission_control.py`, `prefix_cache.py`, `simulation.py`. |
| [Day-11-Disaggregated-LLM-Serving/results/](Day-11-Disaggregated-LLM-Serving/results/) | `latency_comparison.csv`, `scaling_results.csv`, and extracted notebook charts. |
| [Day-12-GPU-Placement-Simulator/README.md](Day-12-GPU-Placement-Simulator/README.md) | Day 12 16-GPU placement simulator documentation, tables & fragmentation charts. |
| [Day-12-GPU-Placement-Simulator/src/](Day-12-GPU-Placement-Simulator/src/) | Python modules: `cluster.py`, `placement.py`, `scheduler.py`, `simulation.py`. |
| [requirements.txt](requirements.txt) | Python dependencies for running the benchmark. |
| [.gitignore](.gitignore) | Git ignore rules for Python, Jupyter, PyTorch/Hugging Face caches, and OS/IDE files. |

---

## Benchmark Results & Proof

### 1. Prompt Length Scaling (`sdpa`, 1024 / 4096 / 8192 Input Tokens)

![Prompt Length Scaling](Day-04-Attention-Optimization/benchmarks/images/prompt_scaling.png)

#### Aggregated Summary (3-Run Medians & Decode Throughput)

| Prompt Tokens | Median TTFT (s) | Mean TTFT (s) | Median Total Latency (s) | Median Output TPS | Median Avg Inter-Token (ms) | Median Decode TPS | Runs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.158205 | 0.171510 | 5.763051 | 11.105229 | 88.236781 | 11.333142 | 3 |
| 4096 | 0.655510 | 0.659256 | 6.273061 | 10.202355 | 89.167479 | 11.214851 | 3 |
| 8192 | 1.653302 | 1.641657 | 7.471834 | 8.565501 | 92.357654 | 10.827473 | 3 |

#### Raw Per-Run Data ([llm_latency_results.csv](Day-04-Attention-Optimization/benchmarks/llm_latency_results.csv))

| Prompt Tokens | Run | TTFT (s) | Total Latency (s) | Output Tokens | Output TPS | Avg Inter-Token (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1 | 0.152191 | 4.815013 | 64 | 13.291762 | 74.013042 |
| 1024 | 2 | 0.158205 | 7.304405 | 64 | 8.761836 | 113.431739 |
| 1024 | 3 | 0.204134 | 5.763051 | 64 | 11.105229 | 88.236781 |
| 4096 | 1 | 0.640746 | 6.232269 | 64 | 10.269133 | 88.754346 |
| 4096 | 2 | 0.655510 | 6.273061 | 64 | 10.202355 | 89.167479 |
| 4096 | 3 | 0.681512 | 7.690241 | 64 | 8.322236 | 111.249666 |
| 8192 | 1 | 1.593261 | 5.636024 | 64 | 11.355522 | 64.170840 |
| 8192 | 2 | 1.653302 | 7.471834 | 64 | 8.565501 | 92.357654 |
| 8192 | 3 | 1.678409 | 7.888726 | 64 | 8.112844 | 98.576460 |

---

### 2. Attention Backend Comparison: `sdpa` vs. `eager`

![SDPA vs Eager Attention](Day-04-Attention-Optimization/benchmarks/images/sdpa_vs_eager.png)

#### 5-Run Median Comparison (Latency, Throughput & Peak VRAM)

| Attention Backend | Prompt Tokens | Median Total Latency (s) | Median Output TPS | Median Peak Memory (GB) |
| :--- | ---: | ---: | ---: | ---: |
| `eager` | 1024 | 6.242118 | 10.252931 | 3.024606 |
| `sdpa` | 1024 | 6.079797 | 10.526668 | 2.974313 |
| `eager` | 4096 | 8.209696 | 7.795660 | 4.598084 |
| `sdpa` | 4096 | 6.158828 | 10.391588 | 3.248475 |

*At `4096` tokens, `sdpa` reduces median total latency by **~25.0%** (`8.210 s` → `6.159 s`) and peak GPU memory by **~29.4%** (`4.598 GB` → `3.248 GB`).*

#### Controlled 5-Run Per-Iteration Data (`benchmark_attention`)

| Attention | Prompt Tokens | Run | Total Latency (s) | Output Tokens | Output TPS | Peak Memory (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sdpa` | 1024 | 1 | 6.729046 | 64 | 9.511006 | 2.974305 |
| `sdpa` | 1024 | 2 | 4.960492 | 64 | 12.901945 | 2.974313 |
| `sdpa` | 1024 | 3 | 6.114698 | 64 | 10.466584 | 2.974313 |
| `sdpa` | 1024 | 4 | 4.382632 | 64 | 14.603096 | 2.974313 |
| `sdpa` | 1024 | 5 | 6.079797 | 64 | 10.526668 | 2.974313 |
| `sdpa` | 4096 | 1 | 5.304830 | 64 | 12.064477 | 3.248452 |
| `sdpa` | 4096 | 2 | 6.753221 | 64 | 9.476960 | 3.248475 |
| `sdpa` | 4096 | 3 | 5.767589 | 64 | 11.096491 | 3.248475 |
| `sdpa` | 4096 | 4 | 6.984521 | 64 | 9.163119 | 3.248475 |
| `sdpa` | 4096 | 5 | 6.158828 | 64 | 10.391588 | 3.248475 |
| `eager` | 1024 | 1 | 6.242118 | 64 | 10.252931 | 3.024598 |
| `eager` | 1024 | 2 | 7.570340 | 64 | 8.454046 | 3.024606 |
| `eager` | 1024 | 3 | 4.222033 | 64 | 15.158575 | 3.024606 |
| `eager` | 1024 | 4 | 5.648314 | 64 | 11.330815 | 3.024606 |
| `eager` | 1024 | 5 | 6.607894 | 64 | 9.685385 | 3.024606 |
| `eager` | 4096 | 1 | 7.800270 | 64 | 8.204844 | 4.598062 |
| `eager` | 4096 | 2 | 8.993863 | 64 | 7.115963 | 4.598084 |
| `eager` | 4096 | 3 | 8.209696 | 64 | 7.795660 | 4.598084 |
| `eager` | 4096 | 4 | 7.919270 | 64 | 8.081553 | 4.598084 |
| `eager` | 4096 | 5 | 8.967416 | 64 | 7.136950 | 4.598084 |

#### Eager Attention TTFT Breakdown (3 Runs, `benchmark_prompt`)

| Prompt Tokens | Run | TTFT (s) | Total Latency (s) | Output Tokens | Output TPS | Avg Inter-Token (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1 | 0.199155 | 8.173037 | 64 | 7.830627 | 126.569551 |
| 1024 | 2 | 0.232061 | 5.369565 | 64 | 11.919030 | 81.547680 |
| 1024 | 3 | 0.175038 | 4.263524 | 64 | 15.011057 | 64.896608 |
| 4096 | 1 | 1.195249 | 6.878647 | 64 | 9.304155 | 90.212678 |
| 4096 | 2 | 1.201271 | 9.033201 | 64 | 7.084975 | 124.316343 |
| 4096 | 3 | 1.270097 | 7.321331 | 64 | 8.741580 | 96.051333 |

---

### 3. SDPA Kernel Dispatch & Microbenchmark on Tesla T4 (`sm_75`)

![SDPA Kernel Microbenchmark](Day-04-Attention-Optimization/benchmarks/images/kernel_microbenchmark.png)

#### Backend Availability & Kernel Microbenchmark (`(1, 12, 512, 128)` FP16, 20 CUDA Event Iterations)

| Backend | T4 (`sm_75`) Status | Avg Latency (ms) | Peak Allocated Memory (MB) | Speedup vs. MATH | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `SDPBackend.MATH` | Available | 1.5390 | 2997.66 | 1.00x | Unfused PyTorch math fallback |
| `SDPBackend.EFFICIENT_ATTENTION` | Available | 0.3407 | 2961.66 | **4.52x** | Dispatched as `fmha_cutlassF_f16_aligned_32x128_rf_sm75` (`98.16%` Self CUDA time) |
| `SDPBackend.FLASH_ATTENTION` | Not Available | — | — | — | Requires GPU architecture `[sm80, sm121]`; T4 is `sm_75` |

* **FP16 Numerical Accuracy:** Maximum output difference between `MATH` and `EFFICIENT_ATTENTION` was `0.000244140625`.

---

### 4. Day 06 — Paged KV Memory Allocator Simulation (`KVCacheAllocator`)

![KV Cache Allocator Lifecycle](Day-06-KV-Memory-Allocator/benchmarks/images/kv_allocator_lifecycle.png)

#### Main Lifecycle Trace (`num_blocks=12`, `block_size=4`, 48 Token Slots)

| Step | Operation | Physical Block Tables | Occupied / Total | Utilization | Free Slots |
| :---: | :--- | :--- | ---: | ---: | ---: |
| 1 | `allocate("R1", 10)` | `R1: [0, 1, 2]` (`ref=1`) | 3 / 12 | 25.00% | 36 |
| 2 | `extend("R1", 5)` | `R1: [0, 1, 2, 3]` (`ref=1`) | 4 / 12 | 33.33% | 32 |
| 3 | `release("R1")` | *(none)* | 0 / 12 | 0.00% | 48 |
| 4 | `allocate("R2", 8)` + `cache_prefix` + `attach("R3")` | `R2: [4, 5]`, `R3: [4, 5]`, `cache: [4, 5]` (`ref=3`) | 2 / 12 | 16.67% | 40 |
| 5 | `release("R2")` | `R3: [4, 5]`, `cache: [4, 5]` (`ref=2`) | 2 / 12 | 16.67% | 40 |
| 6 | `extend("R3", 6)` | `R3: [4, 5, 6, 7]` (`4,5: ref=2`; `6,7: ref=1`) | 4 / 12 | 33.33% | 32 |
| 7 | `release("R3")` | `cache: [4, 5]` (`ref=1`) | 2 / 12 | 16.67% | 40 |
| 8 | `evict_prefix("transformer_prefix")` | *(none)* | 0 / 12 | 0.00% | 48 |

#### Capacity Exhaustion & Non-Contiguous Reclamation (`num_blocks=3`, `block_size=4`)

| Step | Operation | Outcome | Request Tables | Utilization |
| :---: | :--- | :--- | :--- | ---: |
| 9 | `allocate("A", 8)` | `ALLOCATED A: [0, 1]` | `A: [0, 1]` | 66.67% |
| 10 | `allocate("B", 8)` | `ALLOCATION FAILED: needs 2 blocks, only 1 free` | `A: [0, 1]` | 66.67% |
| 11 | `release("A")` + `allocate("B", 8)` | `ALLOCATED B: [2, 0]` (non-contiguous reuse) | `B: [2, 0]` | 66.67% |

---

### 5. Day 07 — Batch Inference Benchmarking (`eager` vs. `sdpa`, Batch Sizes `1, 2, 4, 8`)

72 experiments across `short` (`128→32`), `medium` (`1024→64`), and `long` (`4096→128`) workloads (**69 succeeded**, **3 OOM** on `eager` `long` `B=8`).

| Long Workload Throughput | Peak GPU Memory (Eager vs. SDPA) |
| :---: | :---: |
| ![Long Throughput](Day-07-Batch-Inference-Benchmark/benchmarks/images/throughput_long.png) | ![Peak Memory Comparison](Day-07-Batch-Inference-Benchmark/benchmarks/images/peak_memory_comparison.png) |

#### Full `eager` vs. `sdpa` Comparison (3-Run Medians)

| Workload | Batch | Eager E2E (ms) | SDPA E2E (ms) | E2E Impr. | Eager TPS | SDPA TPS | TPS Impr. | Eager Mem (GB) | SDPA Mem (GB) | Mem Change |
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

---

### 6. Day 08 — Multi-Replica Serving & Failover (`gateway-1` + `worker-1`, `worker-2`)

![Multi-Replica Gateway Routing & Failover](Day-08-Multi-Replica-Serving/benchmarks/images/replica_failover_routing.png)

| Phase | Scenario | Total Requests | `worker-1` (`:8001`) | `worker-2` (`:8002`) | Worker Health |
| :---: | :--- | ---: | ---: | ---: | :--- |
| 1 | Both workers healthy | 10 | 5 | 5 | Both `healthy` (`150.08–151.41 ms`) |
| 2 | `worker-2` failed | 10 | 10 | 0 | `worker-1` healthy, `worker-2` unhealthy |
| 3 | `worker-2` recovered | 10 | 5 | 5 | Both `healthy` |
| 4 | Teardown → `gateway` + `worker-2` restarted | 10 | 0 | 10 | `worker-1` unhealthy, `worker-2` healthy |
| 5 | `worker-1` recovered (final check) | 20 | 10 | 10 | Both `healthy` |

---

### 7. Day 09 — Tensor Parallelism Simulation (`tp_size = 4`, 1x Tesla T4)

![Tensor Parallelism Benchmark & Precision](Day-09-Tensor-Parallelism/benchmarks/images/tp_benchmark_and_precision.png)

| Execution Mode / Precision | Median Latency (ms) | Relative | Max Abs Diff | Mean Abs Diff | `allclose` Check |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Baseline (`X @ W`) | 0.186 | 1.00x | — | — | — |
| Column-Parallel (`4` shards + `cat`) | 0.268 | +44.1% | 0.125 (FP16) | 0.01244 (FP16) | `False` (`1e-2`) |
| Row-Parallel (`4` shards + `stack`/`sum`) | 0.302 | +62.4% | — | — | `False` (`1e-2` FP16) |
| Column-Parallel (`GPU FP32`) | — | — | 0.000259 | 2.87e-05 | `True` (`atol=1e-3, rtol=1e-4`) |
| Column-Parallel (`CPU FP64`) | — | — | 0.0 | 0.0 | `True` (`atol=1e-10, rtol=1e-10`) |

---

### 8. Day 10 — Pipeline Parallelism Simulation (`4` Stages × `4` Micro-batches)

| Balanced Schedule (`70 ms`) | Utilization Comparison (`70 ms` vs. `130 ms`) |
| :---: | :---: |
| ![Balanced Pipeline Gantt](Day-10-Pipeline-Parallelism/benchmarks/images/pipeline_gantt_balanced.png) | ![Pipeline Utilization Comparison](Day-10-Pipeline-Parallelism/benchmarks/images/pipeline_utilization_comparison.png) |

| Scenario | Stage Times (ms) | Total Time (ms) | Bottleneck GPU Utilization | Non-Bottleneck GPU Utilization |
| :--- | :--- | ---: | ---: | ---: |
| Balanced | `[10, 10, 10, 10]` | `70` | `57.14%` (all GPUs) | `57.14%` (`30 ms` bubble) |
| Imbalanced | `[10, 10, 25, 10]` | `130` (`+85.7%`) | `76.92%` (`GPU 2`) | `30.77%` (`90 ms` bubble) |

---

### 9. Day 11 — Disaggregated LLM Serving ([Day-11-Disaggregated-LLM-Serving/](Day-11-Disaggregated-LLM-Serving/))

![Disaggregated LLM Serving Architecture](Day-11-Disaggregated-LLM-Serving/diagrams/architecture.png)

| Experiment | Baseline | Optimized | Key Gain |
| :--- | :--- | :--- | :--- |
| Colocated vs. Disaggregated (`2P + 2D`, `100 Gbps`) | `35.925 s` avg | **`30.598 s` avg** | **`-14.83%`** avg latency |
| Decode-Heavy Scaling (`2P + 2D → 4P + 8D`) | `30.598 s` avg | **`14.964 s` avg** | **`-51.1%`** avg latency |
| Prefix Caching (`12` requests, `3` shared prefixes) | `29.85 s` prefill | **`11.85 s` prefill** | **`-60.30%`** prefill work (`9` hits) |
| Admission Control (`100` requests, `72 GiB` KV) | `4.0%` at `2 GiB` | **`100.0%` at `72 GiB`** | Zero OOM overflows |

---

### 10. Day 12 — GPU Placement Simulator ([Day-12-GPU-Placement-Simulator/](Day-12-GPU-Placement-Simulator/))

![GPU Memory Fragmentation Simulation](Day-12-GPU-Placement-Simulator/results/charts/memory_fragmentation.png)

| Experiment | Result | Details |
| :--- | :--- | :--- |
| Priority + Quota Scheduler (`16 × 80 GB`) | `8/10` allocated (`266 GB`, `20.78%`) | `W6` (multi-GPU) & `W10` (`free` quota `2/2`) queued |
| Algorithm Comparison (`first`/`best`/`worst_fit`) | `8/10` allocated across all three | `266 GB` used, `1,014 GB` free |
| External Fragmentation (`50 GB` used per GPU) | `60 GB` single-GPU **FAILED** | `480 GB` total free, max `30 GB`/GPU |
| Multi-GPU Recovery (`30 GB × 2` GPUs) | **SUCCEEDED** | Allocated on `GPU 0` & `GPU 1` (`80 GB` used each) |

---

## Quick Start

### 1. Run in Google Colab (Recommended)
Open [LLM_Inference_Latency_benchmark.ipynb](Day-04-Attention-Optimization/notebooks/LLM_Inference_Latency_benchmark.ipynb) in Google Colab with a GPU runtime (e.g., T4) enabled.

### 2. Run Locally (GPU Required)
Install the required dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** [llm_inference_latency_benchmark.py](Day-04-Attention-Optimization/notebooks/llm_inference_latency_benchmark.py) is a direct Colab export containing notebook magics (`!pip`, `!nvidia-smi`), `display()`, and `google.colab.files.download()`. To run it as a standalone local script, remove or adapt those Colab-specific calls.

## Documentation

* **Day 04 — Attention Optimization:** [Day-04-Attention-Optimization/report.md](Day-04-Attention-Optimization/report.md)
* **Day 06 — KV Memory Allocator:** [Day-06-KV-Memory-Allocator/report.md](Day-06-KV-Memory-Allocator/report.md)
* **Day 07 — Batch Inference Benchmarking:** [Day-07-Batch-Inference-Benchmark/report.md](Day-07-Batch-Inference-Benchmark/report.md)
* **Day 08 — Multi-Replica Serving:** [Day-08-Multi-Replica-Serving/report.md](Day-08-Multi-Replica-Serving/report.md)
* **Day 09 — Tensor Parallelism:** [Day-09-Tensor-Parallelism/report.md](Day-09-Tensor-Parallelism/report.md)
* **Day 10 — Pipeline Parallelism:** [Day-10-Pipeline-Parallelism/report.md](Day-10-Pipeline-Parallelism/report.md)
* **Day 11 — Disaggregated LLM Serving:** [Day-11-Disaggregated-LLM-Serving/README.md](Day-11-Disaggregated-LLM-Serving/README.md)
* **Day 12 — GPU Placement Simulator:** [Day-12-GPU-Placement-Simulator/README.md](Day-12-GPU-Placement-Simulator/README.md)
