# Day 12 — GPU Placement Simulator

A Python simulation of a **16-GPU × 80 GB VRAM (`1,280 GB` total)** cluster evaluating bin-packing placement algorithms (`first_fit`, `best_fit`, `worst_fit`), priority scheduling, per-customer quotas, multi-GPU allocation, resource release, and external VRAM fragmentation.

---

## Repository Structure

```text
Day-12-GPU-Placement-Simulator/
├── notebooks/
│   └── LLM_INFERENCE_DAY_12_.ipynb
├── src/
│   ├── cluster.py
│   ├── placement.py
│   ├── scheduler.py
│   └── simulation.py
├── results/
│   ├── algorithm_comparison.csv
│   ├── allocation_log.csv
│   └── charts/
│       ├── gpu_memory_allocation.png
│       ├── algorithm_comparison.png
│       └── memory_fragmentation.png
├── README.md
└── requirements.txt
```

| Module / File | Description |
| :--- | :--- |
| [src/cluster.py](src/cluster.py) | Virtual 16-GPU cluster initializer, VRAM checks, `allocate_multi_gpu`, `release_workload`, and status reporting. |
| [src/placement.py](src/placement.py) | `first_fit`, `best_fit`, and `worst_fit` GPU bin-packing algorithms. |
| [src/scheduler.py](src/scheduler.py) | Priority-ordered scheduler with per-customer quotas (`enterprise: 8`, `pro: 4`, `free: 2`). |
| [src/simulation.py](src/simulation.py) | End-to-end runner reproducing CSV results and fragmentation checks. |
| [notebooks/LLM_INFERENCE_DAY_12_.ipynb](notebooks/LLM_INFERENCE_DAY_12_.ipynb) | Original 26-cell Google Colab notebook with all outputs and plots. |

---

## Results

### 1. GPU Memory Allocation (`best_fit`, Priority + Quota Scheduler)

![GPU Memory Allocation Across 16 GPUs](results/charts/gpu_memory_allocation.png)

| Workload | Model | Customer | Assigned GPU | Memory (GB) | Priority |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `W1` | `Llama-70B` | `enterprise` | 0 | 70 | 3 |
| `W4` | `Qwen-32B` | `enterprise` | 1 | 60 | 3 |
| `W9` | `Vision-Model` | `enterprise` | 2 | 30 | 3 |
| `W2` | `Llama-7B` | `pro` | 1 | 20 | 2 |
| `W5` | `Stable-Diffusion` | `pro` | 2 | 25 | 2 |
| `W8` | `Qwen-14B` | `pro` | 3 | 35 | 2 |
| `W3` | `Mistral-7B` | `free` | 2 | 18 | 1 |
| `W7` | `Embedding-Model` | `free` | 0 | 8 | 1 |

* **Waiting Requests (`2`):** `W6` (`Llama-70B-TP`, `gpu_count=2` skipped by single-GPU scheduler) and `W10` (`Small-LLM`, `free` quota `2/2` reached).
* **Resource Release Check:** Releasing `W1` (`70 GB`) from `GPU 0` reduced its used VRAM from `78 GB → 8 GB` (`72 GB` free) and utilization from `90% → 15%`.

### 2. Algorithm Comparison ([results/algorithm_comparison.csv](results/algorithm_comparison.csv))

![GPU Scheduling Algorithm Comparison](results/charts/algorithm_comparison.png)

| Algorithm | Successful Workloads | Waiting Workloads | Used VRAM (GB) | Free VRAM (GB) | Memory Utilization (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `first_fit` | 8 | 2 | 266 | 1014 | 20.78% |
| `best_fit` | 8 | 2 | 266 | 1014 | 20.78% |
| `worst_fit` | 8 | 2 | 266 | 1014 | 20.78% |

### 3. External Memory Fragmentation & Multi-GPU Recovery

![GPU Memory Fragmentation Simulation](results/charts/memory_fragmentation.png)

* **Setup:** `50 GB` allocated on every GPU (`800 GB` used, `480 GB` free across 16 GPUs, **max `30 GB` free per GPU**).
* **Single-GPU `60 GB` Request:** **FAILED** (`INSUFFICIENT MEMORY`) despite `480 GB` total free VRAM.
* **Multi-GPU `30 GB × 2` Request:** **SUCCEEDED** (`GPU 0` and `GPU 1` allocated to `80 GB` used / `0 GB` free).

---

## Quick Start

```bash
cd Day-12-GPU-Placement-Simulator
pip install -r requirements.txt
python src/simulation.py
```
