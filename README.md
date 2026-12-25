# LLM Inference Optimization — Day 04: Attention Optimization

A reproducible benchmarking and kernel-profiling study of autoregressive LLM inference latency, memory usage, and attention backend performance on an **NVIDIA Tesla T4** GPU using **Qwen/Qwen2.5-1.5B-Instruct**.

> **Scope:** This repository currently contains **Day 04 (`Day-04-Attention-Optimization/`)** of the `llm-inference-optimization` series.

## Overview

This repository contains the benchmark notebook, exported Python script, raw latency measurements, and visual charts evaluating:

1. **Prompt Length Scaling (Prefill vs. Decode):** Measuring Time-to-First-Token (TTFT), total generation latency, decode throughput, and average inter-token latency across `1024`, `4096`, and `8192` input tokens.
2. **Attention Backend Comparison (`sdpa` vs. `eager`):** Comparing PyTorch Scaled Dot-Product Attention (SDPA) against eager attention on latency, throughput, and peak VRAM allocation at `1024` and `4096` tokens.
3. **SDPA Kernel Dispatch & Microbenchmarking:** Profiling `F.scaled_dot_product_attention` on Turing (`sm_75`), verifying backend availability (`MATH`, `EFFICIENT_ATTENTION`, `FLASH_ATTENTION`), and benchmarking `MATH` vs. `EFFICIENT_ATTENTION` kernels directly with CUDA events.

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
├── README.md
├── requirements.txt
└── .gitignore
```

| Path | Description |
| :--- | :--- |
| [Day-04-Attention-Optimization/notebooks/LLM_Inference_Latency_benchmark.ipynb](Day-04-Attention-Optimization/notebooks/LLM_Inference_Latency_benchmark.ipynb) | Primary Google Colab notebook with full code, outputs, and profiling tables. |
| [Day-04-Attention-Optimization/notebooks/llm_inference_latency_benchmark.py](Day-04-Attention-Optimization/notebooks/llm_inference_latency_benchmark.py) | Exported Python script version of the Colab notebook. |
| [Day-04-Attention-Optimization/benchmarks/llm_latency_results.csv](Day-04-Attention-Optimization/benchmarks/llm_latency_results.csv) | Raw per-run benchmark results for `sdpa` across 1024, 4096, and 8192 prompt tokens. |
| [Day-04-Attention-Optimization/benchmarks/images/](Day-04-Attention-Optimization/benchmarks/images/) | Generated benchmark charts (`prompt_scaling.png`, `sdpa_vs_eager.png`, `kernel_microbenchmark.png`). |
| [Day-04-Attention-Optimization/report.md](Day-04-Attention-Optimization/report.md) | Detailed methodology, hardware specs, observed metrics, and technical findings. |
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

For full experimental methodology and analysis, see [Day-04-Attention-Optimization/report.md](Day-04-Attention-Optimization/report.md).
