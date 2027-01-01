"""End-to-end simulation runner comparing colocated vs. disaggregated LLM serving."""

import os
import pandas as pd

from kv_cache import calculate_kv_cache, calculate_transfer_time
from prefix_cache import DEFAULT_CACHE_WORKLOAD
from scheduler import run_cache_aware_scheduler, summarize_scheduler

CONFIG = {
    "num_layers": 32,
    "num_kv_heads": 8,
    "head_dim": 128,
    "bytes_per_element": 2,
    "prefill_workers": 2,
    "decode_workers": 2,
    "colocated_workers": 2,
    "prefill_tokens_per_sec": 2000,
    "decode_tokens_per_sec": 100,
    "network_bandwidth_gbps": 100,
    "network_latency_ms": 2,
    "random_seed": 42,
}

DEFAULT_REQUESTS = [
    {"id": "A", "prompt_tokens": 20000, "output_tokens": 100},
    {"id": "B", "prompt_tokens": 500,   "output_tokens": 3000},
    {"id": "C", "prompt_tokens": 12000, "output_tokens": 200},
    {"id": "D", "prompt_tokens": 1000,  "output_tokens": 1500},
    {"id": "E", "prompt_tokens": 6000,  "output_tokens": 300},
    {"id": "F", "prompt_tokens": 2000,  "output_tokens": 1000},
    {"id": "G", "prompt_tokens": 10000, "output_tokens": 150},
    {"id": "H", "prompt_tokens": 800,   "output_tokens": 2500},
]

WORKER_CONFIGS = [
    (1, 1),
    (2, 2),
    (4, 2),
    (2, 4),
    (4, 4),
    (8, 4),
    (4, 8),
    (8, 8),
]


def simulate_colocated(requests, num_workers: int = 2, config: dict = None) -> pd.DataFrame:
    """Baseline colocated serving where each worker runs prefill and decode sequentially."""
    cfg = config or CONFIG
    worker_available = [0.0] * num_workers
    results = []

    for req in requests:
        worker_id = min(range(num_workers), key=lambda i: worker_available[i])
        start_time = worker_available[worker_id]
        prefill_time = req["prompt_tokens"] / cfg["prefill_tokens_per_sec"]
        decode_time = req["output_tokens"] / cfg["decode_tokens_per_sec"]
        completion_time = start_time + prefill_time + decode_time
        worker_available[worker_id] = completion_time

        results.append({
            "id": req["id"],
            "worker": worker_id,
            "start_time": start_time,
            "prefill_time": prefill_time,
            "decode_time": decode_time,
            "completion_time": completion_time,
            "total_latency": completion_time,
        })

    return pd.DataFrame(results)


def simulate_disaggregated(
    requests,
    num_prefill_workers: int = 2,
    num_decode_workers: int = 2,
    config: dict = None,
) -> pd.DataFrame:
    """Disaggregated serving with separate prefill/decode pools and KV network transfer."""
    cfg = config or CONFIG
    prefill_available = [0.0] * num_prefill_workers
    decode_available = [0.0] * num_decode_workers
    results = []

    for req in requests:
        prefill_worker = min(range(num_prefill_workers), key=lambda i: prefill_available[i])
        prefill_start = prefill_available[prefill_worker]
        prefill_time = req["prompt_tokens"] / cfg["prefill_tokens_per_sec"]
        prefill_end = prefill_start + prefill_time
        prefill_available[prefill_worker] = prefill_end

        kv_bytes = calculate_kv_cache(
            req["prompt_tokens"],
            num_layers=cfg["num_layers"],
            num_kv_heads=cfg["num_kv_heads"],
            head_dim=cfg["head_dim"],
            bytes_per_element=cfg["bytes_per_element"],
        )
        transfer_time = (
            calculate_transfer_time(kv_bytes, cfg["network_bandwidth_gbps"]) / 1000
            + cfg["network_latency_ms"] / 1000
        )
        transfer_end = prefill_end + transfer_time

        decode_worker = min(range(num_decode_workers), key=lambda i: decode_available[i])
        decode_start = max(transfer_end, decode_available[decode_worker])
        decode_time = req["output_tokens"] / cfg["decode_tokens_per_sec"]
        completion_time = decode_start + decode_time
        decode_available[decode_worker] = completion_time

        results.append({
            "id": req["id"],
            "prefill_worker": prefill_worker,
            "decode_worker": decode_worker,
            "prefill_start": prefill_start,
            "prefill_time": prefill_time,
            "transfer_time": transfer_time,
            "decode_start": decode_start,
            "decode_time": decode_time,
            "completion_time": completion_time,
            "total_latency": completion_time,
        })

    return pd.DataFrame(results)


def main():
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)

    colocated = simulate_colocated(DEFAULT_REQUESTS, CONFIG["colocated_workers"])
    disagg = simulate_disaggregated(
        DEFAULT_REQUESTS, CONFIG["prefill_workers"], CONFIG["decode_workers"]
    )

    latency_comparison = pd.DataFrame([
        {
            "Architecture": "Colocated (2 workers)",
            "Average Latency (s)": round(colocated["total_latency"].mean(), 3),
            "Maximum Latency (s)": round(colocated["total_latency"].max(), 3),
            "P95 Latency (s)": round(colocated["total_latency"].quantile(0.95), 3),
        },
        {
            "Architecture": "Disaggregated (2P + 2D, 100 Gbps)",
            "Average Latency (s)": round(disagg["total_latency"].mean(), 3),
            "Maximum Latency (s)": round(disagg["total_latency"].max(), 3),
            "P95 Latency (s)": round(disagg["total_latency"].quantile(0.95), 3),
        },
    ])
    latency_comparison.to_csv(os.path.join(results_dir, "latency_comparison.csv"), index=False)

    scaling_rows = []
    for pw, dw in WORKER_CONFIGS:
        res = simulate_disaggregated(DEFAULT_REQUESTS, pw, dw)
        scaling_rows.append({
            "Prefill Workers": pw,
            "Decode Workers": dw,
            "Average Latency (s)": round(res["total_latency"].mean(), 3),
            "Maximum Latency (s)": round(res["total_latency"].max(), 3),
            "P95 Latency (s)": round(res["total_latency"].quantile(0.95), 3),
        })
    scaling_df = pd.DataFrame(scaling_rows)
    scaling_df.to_csv(os.path.join(results_dir, "scaling_results.csv"), index=False)

    sched_cfg = {
        "prefill_workers": 2,
        "decode_workers": 2,
        "prefill_rate": 2000,
        "decode_rate": 100,
        "network_bandwidth_gbps": 100,
        "network_latency_ms": 2,
        "kv_capacity_gib": 72,
        "arrival_interval": 0.5,
    }
    no_cache = run_cache_aware_scheduler(DEFAULT_CACHE_WORKLOAD, sched_cfg, enable_cache=False)
    with_cache = run_cache_aware_scheduler(DEFAULT_CACHE_WORKLOAD, sched_cfg, enable_cache=True)
    print("=== Colocated vs Disaggregated ===")
    print(latency_comparison.to_string(index=False))
    print("\n=== Worker Scaling Matrix ===")
    print(scaling_df.to_string(index=False))
    print("\n=== Cache-Aware Scheduler ===")
    print(pd.DataFrame([
        summarize_scheduler("Without Cache", no_cache),
        summarize_scheduler("With Cache", with_cache),
    ]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
