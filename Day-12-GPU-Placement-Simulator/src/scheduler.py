"""Priority-based GPU scheduler with per-customer quotas."""

from collections import defaultdict
from cluster import initialize_cluster
from placement import ALGORITHMS

CUSTOMER_QUOTAS = {
    "enterprise": 8,
    "pro": 4,
    "free": 2,
}

DEFAULT_WORKLOADS = [
    {"id": "W1",  "customer": "enterprise", "model": "Llama-70B",        "memory": 70, "priority": 3, "gpu_count": 1, "load": 75},
    {"id": "W2",  "customer": "pro",        "model": "Llama-7B",         "memory": 20, "priority": 2, "gpu_count": 1, "load": 30},
    {"id": "W3",  "customer": "free",       "model": "Mistral-7B",       "memory": 18, "priority": 1, "gpu_count": 1, "load": 25},
    {"id": "W4",  "customer": "enterprise", "model": "Qwen-32B",         "memory": 60, "priority": 3, "gpu_count": 1, "load": 65},
    {"id": "W5",  "customer": "pro",        "model": "Stable-Diffusion", "memory": 25, "priority": 2, "gpu_count": 1, "load": 40},
    {"id": "W6",  "customer": "enterprise", "model": "Llama-70B-TP",     "memory": 45, "priority": 3, "gpu_count": 2, "load": 60},
    {"id": "W7",  "customer": "free",       "model": "Embedding-Model",  "memory": 8,  "priority": 1, "gpu_count": 1, "load": 15},
    {"id": "W8",  "customer": "pro",        "model": "Qwen-14B",         "memory": 35, "priority": 2, "gpu_count": 1, "load": 50},
    {"id": "W9",  "customer": "enterprise", "model": "Vision-Model",     "memory": 30, "priority": 3, "gpu_count": 1, "load": 45},
    {"id": "W10", "customer": "free",       "model": "Small-LLM",        "memory": 12, "priority": 1, "gpu_count": 1, "load": 20},
]


def schedule_workloads(workloads: list, algorithm: str = "best_fit", quotas: dict = None):
    """Schedule single-GPU workloads in descending priority order respecting customer quotas."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    limits = quotas or CUSTOMER_QUOTAS
    place_fn = ALGORITHMS[algorithm]
    cluster = initialize_cluster()
    customer_usage = defaultdict(int)
    allocation_log = []
    waiting_queue = []

    ordered = sorted(workloads, key=lambda w: w["priority"], reverse=True)
    for workload in ordered:
        customer = workload["customer"]
        memory = workload["memory"]

        if workload["gpu_count"] != 1:
            waiting_queue.append(workload)
            continue

        if customer_usage[customer] + workload["gpu_count"] > limits[customer]:
            waiting_queue.append(workload)
            continue

        gpu = place_fn(cluster, memory)
        if gpu is None:
            waiting_queue.append(workload)
            continue

        gpu["used_vram"] += memory
        gpu["utilization"] = min(100, gpu["utilization"] + workload["load"])
        gpu["workloads"].append(workload["id"])
        customer_usage[customer] += 1

        allocation_log.append({
            "workload": workload["id"],
            "model": workload["model"],
            "customer": customer,
            "gpu": gpu["gpu_id"],
            "memory": memory,
            "priority": workload["priority"],
        })

    return cluster, allocation_log, waiting_queue
