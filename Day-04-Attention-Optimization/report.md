  # Day 04 — Attention Optimization: Experiment & Benchmarking Report

This document records the complete experimental setup, methodology, raw and aggregated results, and technical findings for **Day 04: Attention Optimization** (`Day-04-Attention-Optimization`).

---

## 1. Environment & Hardware

All recorded measurements were executed in a **Google Colab** GPU runtime:

| Component | Observed Specification |
| :--- | :--- |
| **GPU** | NVIDIA Tesla T4 (`sm_75`, Turing architecture) |
| **GPU Memory** | `14.56 GB` reported by PyTorch (`15,360 MiB` in `nvidia-smi`) |
| **NVIDIA Driver** | `580.82.07` |
| **CUDA Version** | `13.0` |
| **PyTorch Version** | `2.14.1+cu130` |
| **Model** | `Qwen/Qwen2.5-1.5B-Instruct` |
| **Precision** | `torch.float16` (FP16) |
| **Device Placement** | `device_map="auto"` (`cuda:0`) |

---

## 2. Experimental Methodology

### 2.1 Synthetic Prompt Construction
Prompts of exact token lengths (`1024`, `4096`, `8192`) are generated deterministically via `create_prompt(token_count)` by encoding a fixed seed sentence without special tokens and repeating/truncating the token IDs to the target length on `model.device` with an all-ones `attention_mask`.

### 2.2 Timing & Streaming Instrumentation
To separate **prefill** latency from **autoregressive decode** latency:
* A custom `TimingStreamer(BaseStreamer)` skips the initial `put()` call (which receives the input prompt) and records `time.perf_counter()` on the second `put()` call (the first generated token).
* `torch.cuda.synchronize()` is called before starting the timer and after `model.generate(...)` completes to ensure accurate GPU execution timing.
* **Warm-up:** Before measured runs, `model.generate(..., max_new_tokens=8, do_sample=False, use_cache=True)` is executed to warm up CUDA kernels and caches.
* **Generation settings:** `max_new_tokens=64`, `min_new_tokens=64` (in `benchmark_prompt`), `do_sample=False` (greedy decoding), `use_cache=True` (KV cache enabled).

### 2.3 Metrics Definitions
* **TTFT (Time to First Token, `ttft_seconds`):** `first_token_time - start_time` (captures prefill + first decode step).
* **Total Latency (`total_latency_seconds`):** `end_time - start_time` for all 64 output tokens.
* **Output Tokens/sec (`output_tokens_per_second`):** `output_tokens / total_latency_seconds`.
* **Decode Time:** `max(total_latency_seconds - ttft_seconds, 0)`.
* **Average Inter-Token Latency (`avg_inter_token_ms`):** `decode_time / (output_tokens - 1) * 1000`.
* **Decode Tokens/sec (`decode_tokens_per_second`):** `(output_tokens - 1) / (total_latency_seconds - ttft_seconds)`.
* **Peak GPU Memory (`peak_memory_gb`):** `torch.cuda.max_memory_allocated() / 1024**3` (reset via `torch.cuda.reset_peak_memory_stats()` per run).

---

## 3. Experiment 1: Prompt Length Scaling (SDPA)

**Configuration:** `attn_implementation="sdpa"`, `repeats=3`, `output_tokens=64`.  
Raw results are stored in [benchmarks/llm_latency_results.csv](benchmarks/llm_latency_results.csv).

![Prompt Length Scaling](benchmarks/images/prompt_scaling.png)

### 3.1 Raw Per-Run Measurements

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

### 3.2 Aggregated Summary (Median & Decode Throughput)

| Prompt Tokens | Median TTFT (s) | Mean TTFT (s) | Median Total Latency (s) | Median Output TPS | Median Avg Inter-Token (ms) | Median Decode TPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 0.158205 | 0.171510 | 5.763051 | 11.105229 | 88.236781 | 11.333142 |
| 4096 | 0.655510 | 0.659256 | 6.273061 | 10.202355 | 89.167479 | 11.214851 |
| 8192 | 1.653302 | 1.641657 | 7.471834 | 8.565501 | 92.357654 | 10.827473 |

**Observations:**
* **TTFT scales super-linearly with prompt length** (`0.158 s` → `0.656 s` → `1.653 s`, a **10.45x** increase from 1024 to 8192 tokens) because prefill attention complexity grows with sequence length.
* **Decode throughput remains relatively stable** (`11.33` → `11.21` → `10.83 tok/s`) because KV caching avoids recomputing past tokens during autoregressive decoding; the slight drop reflects larger KV-cache memory reads per step.

---

## 4. Experiment 2: Eager Attention Latency & TTFT

**Configuration:** `model.set_attn_implementation("eager")`, `repeats=3`, `output_tokens=64`.

| Prompt Tokens | Run | TTFT (s) | Total Latency (s) | Output Tokens | Output TPS | Avg Inter-Token (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1 | 0.199155 | 8.173037 | 64 | 7.830627 | 126.569551 |
| 1024 | 2 | 0.232061 | 5.369565 | 64 | 11.919030 | 81.547680 |
| 1024 | 3 | 0.175038 | 4.263524 | 64 | 15.011057 | 64.896608 |
| 4096 | 1 | 1.195249 | 6.878647 | 64 | 9.304155 | 90.212678 |
| 4096 | 2 | 1.201271 | 9.033201 | 64 | 7.084975 | 124.316343 |
| 4096 | 3 | 1.270097 | 7.321331 | 64 | 8.741580 | 96.051333 |

At `4096` tokens, eager attention TTFT (`1.195–1.270 s`) is nearly **2x slower** than SDPA (`0.641–0.682 s`).

---

## 5. Experiment 3: Controlled SDPA vs. Eager Comparison (Latency & Memory)

**Configuration:** `benchmark_attention()` with 2 warm-up runs (`max_new_tokens=16`), `runs=5` measured runs (`max_new_tokens=64`), explicit `gc.collect()` and `torch.cuda.empty_cache()` between sequence lengths.

![SDPA vs Eager Attention](benchmarks/images/sdpa_vs_eager.png)

### 5.1 5-Run Median Comparison

| Attention Backend | Prompt Tokens | Median Latency (s) | Median Output TPS | Median Peak Memory (GB) |
| :--- | ---: | ---: | ---: | ---: |
| `eager` | 1024 | 6.242118 | 10.252931 | 3.024606 |
| `sdpa` | 1024 | 6.079797 | 10.526668 | 2.974313 |
| `eager` | 4096 | 8.209696 | 7.795660 | 4.598084 |
| `sdpa` | 4096 | 6.158828 | 10.391588 | 3.248475 |

**Observations:**
* At `1024` tokens, `sdpa` and `eager` perform similarly (`6.08 s` vs `6.24 s`), with `sdpa` using slightly less memory (`2.97 GB` vs `3.02 GB`).
* At `4096` tokens, `eager` materializes the full $O(N^2)$ attention matrix, spiking peak memory to `4.598 GB` and slowing median latency to `8.210 s`. `sdpa` keeps peak memory at `3.248 GB` (**29.4% reduction**) and median latency at `6.159 s` (**25.0% faster**).

---

## 6. Experiment 4: SDPA Kernel Dispatch & Microbenchmarking

To verify which low-level CUDA kernel PyTorch executes under `sdpa` on the Tesla T4 (`sm_75`), synthetic FP16 tensors of shape `(1, 12, 512, 128)` were profiled and benchmarked.

![SDPA Kernel Microbenchmark](benchmarks/images/kernel_microbenchmark.png)

### 6.1 Available `SDPBackend` Options & Support on Tesla T4 (`sm_75`)

| Backend | Status on Tesla T4 (`sm_75`) | Notes |
| :--- | :--- | :--- |
| `SDPBackend.MATH` | **SUCCESS** | Standard unfused PyTorch math fallback. |
| `SDPBackend.EFFICIENT_ATTENTION` | **SUCCESS** | CUTLASS memory-efficient attention (`fmha_cutlassF_f16_aligned_32x128_rf_sm75`). |
| `SDPBackend.FLASH_ATTENTION` | **NOT AVAILABLE** | PyTorch warning: *"Flash attention only supports gpu architectures in the range [sm80, sm121]. Attempting to run on a sm 7.5 gpu."* |

### 6.2 `torch.profiler` Dispatch Trace
Profiling `F.scaled_dot_product_attention(q, k, v)` confirmed that PyTorch automatically dispatches:
* `aten::_scaled_dot_product_efficient_attention` → `aten::_efficient_attention_forward` → `fmha_cutlassF_f16_aligned_32x128_rf_sm75`
* **Self CUDA time:** `317.399 us` (`98.16%` of `323.350 us` total CUDA time).

### 6.3 Kernel Microbenchmark (`MATH` vs. `EFFICIENT_ATTENTION`)
Measured using `torch.cuda.Event(enable_timing=True)` over 20 iterations after 5 warm-up iterations:

| Kernel Backend | Avg Latency (ms) | Peak Allocated Memory (MB) | Speedup vs. MATH |
| :--- | ---: | ---: | ---: |
| `MATH` | 1.5390 | 2997.66 | 1.00x |
| `EFFICIENT_ATTENTION` | 0.3407 | 2961.66 | **4.52x** |

* **Numerical Accuracy:** Maximum absolute output difference between `MATH` and `EFFICIENT_ATTENTION` in FP16 was `0.000244140625` ($2^{-12}$).

---

## 7. Notes & Limitations

1. **Colab Runtime Variance:** Shared cloud GPU scheduling on Colab introduces run-to-run variance in decode latency (e.g., `4.81 s` to `7.30 s` at 1024 tokens), which is why median values are reported alongside raw runs.
2. **Eager Memory Scaling:** `8192` tokens was intentionally omitted for `eager` attention to avoid excessive latency/OOM pressure from $O(N^2)$ attention score materialization on the 14.56 GB T4.
3. **Summary CSV:** The notebook code exports both `llm_latency_results.csv` and `llm_latency_summary.csv`; only `llm_latency_results.csv` is committed in this repository.
