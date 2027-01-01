"""Cache-aware disaggregated scheduler combining admission control and prefix caching."""

import heapq
import pandas as pd

from kv_cache import bytes_to_gib, calculate_kv_cache, calculate_transfer_time
from prefix_cache import DEFAULT_PREFIX_TOKENS


def run_cache_aware_scheduler(
    workload,
    config: dict,
    prefix_tokens_map: dict = None,
    enable_cache: bool = True,
) -> pd.DataFrame:
    """Schedule requests across prefill/decode pools with optional prefix caching."""
    if prefix_tokens_map is None:
        prefix_tokens_map = DEFAULT_PREFIX_TOKENS

    prefill_workers = [0.0] * config["prefill_workers"]
    decode_workers = [0.0] * config["decode_workers"]
    prefix_cache = {}
    active_requests = []
    active_memory = 0.0
    results = []

    for index, req in enumerate(workload):
        arrival = index * config["arrival_interval"]

        while active_requests and active_requests[0][0] <= arrival:
            _, memory, _ = heapq.heappop(active_requests)
            active_memory -= memory

        kv_bytes = calculate_kv_cache(req["prompt"], req["output"])
        required_memory = bytes_to_gib(kv_bytes)
        available_memory = config["kv_capacity_gib"] - active_memory

        if required_memory > available_memory:
            results.append({
                "Request": req["id"],
                "Cache Hit": False,
                "Status": "Rejected",
                "Prefill Time": 0.0,
                "Transfer Time": 0.0,
                "Decode Time": 0.0,
                "Total Latency": 0.0,
                "KV Memory (GiB)": required_memory,
            })
            continue

        cache_hit = enable_cache and req["prefix"] in prefix_cache
        if cache_hit:
            reusable_tokens = prefix_tokens_map[req["prefix"]]
            new_prefill_tokens = max(0, req["prompt"] - reusable_tokens)
            cache_ready_time = prefix_cache[req["prefix"]]
        else:
            new_prefill_tokens = req["prompt"]
            cache_ready_time = arrival

        prefill_worker = min(range(len(prefill_workers)), key=lambda i: prefill_workers[i])
        prefill_start = max(arrival, cache_ready_time, prefill_workers[prefill_worker])
        prefill_time = new_prefill_tokens / config["prefill_rate"]
        prefill_end = prefill_start + prefill_time
        prefill_workers[prefill_worker] = prefill_end

        if not cache_hit and enable_cache:
            prefix_cache[req["prefix"]] = prefill_end

        transfer_time = (
            calculate_transfer_time(kv_bytes, config["network_bandwidth_gbps"]) / 1000
            + config["network_latency_ms"] / 1000
        )

        decode_worker = min(range(len(decode_workers)), key=lambda i: decode_workers[i])
        decode_start = max(prefill_end + transfer_time, decode_workers[decode_worker])
        decode_time = req["output"] / config["decode_rate"]
        completion_time = decode_start + decode_time
        decode_workers[decode_worker] = completion_time

        active_memory += required_memory
        heapq.heappush(active_requests, (completion_time, required_memory, req["id"]))

        results.append({
            "Request": req["id"],
            "Cache Hit": cache_hit,
            "Status": "Accepted",
            "Prefill Time": prefill_time,
            "Transfer Time": transfer_time,
            "Decode Time": decode_time,
            "Total Latency": completion_time - arrival,
            "KV Memory (GiB)": required_memory,
        })

    return pd.DataFrame(results)


def summarize_scheduler(name: str, df: pd.DataFrame) -> dict:
    """Aggregate accepted/rejected counts, cache hits, latency, and total prefill time."""
    accepted = df[df["Status"] == "Accepted"]
    return {
        "Architecture": name,
        "Accepted Requests": len(accepted),
        "Rejected Requests": len(df) - len(accepted),
        "Cache Hits": int(accepted["Cache Hit"].sum()) if len(accepted) else 0,
        "Average Latency (s)": float(accepted["Total Latency"].mean()) if len(accepted) else 0.0,
        "Maximum Latency (s)": float(accepted["Total Latency"].max()) if len(accepted) else 0.0,
        "Total Prefill Time (s)": float(accepted["Prefill Time"].sum()) if len(accepted) else 0.0,
    }
