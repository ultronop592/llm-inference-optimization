"""Memory-aware admission controller for LLM serving."""

import heapq
import pandas as pd

from kv_cache import bytes_to_gib, calculate_kv_cache


def simulate_admission_control(
    workload,
    capacity_gib: float = 72.0,
    arrival_interval: float = 0.2,
    num_requests: int = 100,
    prefill_tokens_per_sec: float = 2000.0,
    decode_tokens_per_sec: float = 100.0,
):
    """Simulate admission control accepting requests only if KV cache fits in GPU memory."""
    events = []
    active_memory = 0.0
    accepted = []
    rejected = []

    incoming = [
        {
            "id": f"REQ-{i + 1}",
            "prompt_tokens": workload[i % len(workload)]["prompt_tokens"],
            "output_tokens": workload[i % len(workload)]["output_tokens"],
            "arrival_time": i * arrival_interval,
        }
        for i in range(num_requests)
    ]

    for req in incoming:
        arrival = req["arrival_time"]
        while events and events[0][0] <= arrival:
            _, memory = heapq.heappop(events)
            active_memory -= memory

        required_memory = bytes_to_gib(
            calculate_kv_cache(req["prompt_tokens"], req["output_tokens"])
        )
        available_memory = capacity_gib - active_memory

        if required_memory <= available_memory:
            service_time = (
                req["prompt_tokens"] / prefill_tokens_per_sec
                + req["output_tokens"] / decode_tokens_per_sec
            )
            completion = arrival + service_time
            active_memory += required_memory
            heapq.heappush(events, (completion, required_memory))
            accepted.append({
                **req,
                "required_memory": required_memory,
                "completion_time": completion,
            })
        else:
            rejected.append({
                **req,
                "required_memory": required_memory,
                "available_memory": available_memory,
            })

    return pd.DataFrame(accepted), pd.DataFrame(rejected)


def sweep_capacity_limits(workload, capacities=None, arrival_interval: float = 0.2) -> pd.DataFrame:
    """Evaluate acceptance rates across a range of KV-cache capacity limits (GiB)."""
    if capacities is None:
        capacities = [2, 4, 8, 16, 32, 72]

    rows = []
    for capacity in capacities:
        accepted, rejected = simulate_admission_control(
            workload,
            capacity_gib=capacity,
            arrival_interval=arrival_interval,
        )
        rows.append({
            "KV Capacity (GiB)": capacity,
            "Accepted": len(accepted),
            "Rejected": len(rejected),
            "Acceptance Rate (%)": len(accepted) / 100 * 100,
        })
    return pd.DataFrame(rows)
