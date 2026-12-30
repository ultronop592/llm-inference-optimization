# Day 09 — Tensor Parallelism Simulation on One Tesla T4

This document records the experimental setup, numerical precision verification, and CUDA event microbenchmark results for **Day 09: Tensor Parallelism** (`Day-09-Tensor-Parallelism`).

---

## 1. Environment & Tensor Setup

| Component | Observed Specification |
| :--- | :--- |
| **PyTorch** | `2.14.1+cu130` |
| **GPU** | `1x` NVIDIA Tesla T4 (`cuda:0`) |
| **Random Seed** | `torch.manual_seed(42)` |
| **Input Tensor `X`** | `(32, 4096)` (`torch.float16`) |
| **Weight Tensor `W`** | `(4096, 4096)` (`torch.float16`) |
| **Output Tensor `Y`** | `(32, 4096)` |
| **Simulated TP Size (`tp_size`)** | `4` shards |

---

## 2. Benchmark & Precision Results

![Tensor Parallelism Benchmark & Precision](benchmarks/images/tp_benchmark_and_precision.png)

### 2.1 CUDA Event Latency Microbenchmark (`warmup=10`, `runs=50`, Median)

| Execution Mode | Description | Median Latency (ms) | Relative to Baseline |
| :--- | :--- | ---: | ---: |
| **Baseline** | `X @ W` | `0.186` | `1.00x` |
| **Column-Parallel Simulation** | `4` shards `(4096, 1024)` + `torch.cat(..., dim=1)` | `0.268` | `+44.1%` overhead |
| **Row-Parallel Simulation** | `4` shards `(32, 1024) @ (1024, 4096)` + `torch.stack(...).sum(dim=0)` | `0.302` | `+62.4%` overhead |

*(Initial single-shot `time.perf_counter()` baseline run measured `0.648 ms`.)*

### 2.2 Column-Parallel Numerical Correctness Verification

| Precision & Device | Max Abs Diff | Mean Abs Diff | Tolerance Check | Result |
| :--- | ---: | ---: | :--- | :--- |
| **GPU FP16** | `0.125` | `0.01244354248046875` | `allclose(atol=0.01, rtol=0.01)` | `False` *(baseline max value `276.5`)* |
| **GPU FP32** | `0.0002593994140625` | `2.8691449188045226e-05` | `allclose(atol=1e-3, rtol=1e-4)` | `True` |
| **CPU FP64** | `0.0` | `0.0` | `allclose(atol=1e-10, rtol=1e-10)` | `True` |

### 2.3 Row-Parallel & All-Reduce SUM Verification

* **Row-parallel shard outputs:** `4` partial tensors of shape `(32, 4096)` reduced via `torch.stack(partial_outputs).sum(dim=0)`.
* **FP16 match (`atol=1e-2, rtol=1e-2`):** `False` (same FP16 rounding magnitude effect).
* **Simulated All-Reduce SUM check:** `[10, 20] + [30, 40] + [50, 60] + [70, 80]` → `tensor([160., 200.], device='cuda:0')`.

---

## 3. Key Findings

1. **Mathematically Exact Sharding:** Column-parallel and row-parallel matrix decompositions match the full matmul with `0.0` max error in CPU FP64 and `2.59e-4` in GPU FP32.
2. **FP16 Rounding Sensitivity:** With output magnitudes reaching `276.5`, differing FP16 accumulation orders across split matmuls produce max differences of `0.125` — failing a strict `0.01` absolute tolerance despite mathematical equivalence.
3. **Single-GPU Simulation Overhead:** Running 4 TP shards sequentially on one Tesla T4 is slower (`0.268–0.302 ms` vs. `0.186 ms`) due to extra kernel launches and `cat`/`stack`/`sum` ops. Real TP achieves speedups by executing shards in parallel across multiple GPUs with high-bandwidth interconnects (e.g., NVLink + NCCL All-Reduce).
