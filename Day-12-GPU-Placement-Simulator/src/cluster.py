"""Virtual GPU cluster state, memory checks, multi-GPU allocation, and release."""

import pandas as pd

NUM_GPUS = 16
GPU_VRAM = 80


def initialize_cluster(num_gpus: int = NUM_GPUS, gpu_vram: int = GPU_VRAM) -> list:
    """Create a fresh virtual GPU cluster."""
    return [
        {
            "gpu_id": gpu_id,
            "total_vram": gpu_vram,
            "used_vram": 0,
            "utilization": 0,
            "workloads": [],
        }
        for gpu_id in range(num_gpus)
    ]


def get_free_memory(gpu: dict) -> int:
    """Return free VRAM (GB) on a GPU."""
    return gpu["total_vram"] - gpu["used_vram"]


def can_allocate(gpu: dict, required_memory: int) -> bool:
    """Check whether a GPU has enough free VRAM."""
    return get_free_memory(gpu) >= required_memory


def allocate_multi_gpu(cluster: list, required_memory: int, gpu_count: int):
    """Allocate required_memory across gpu_count GPUs with the most free VRAM."""
    candidates = [gpu for gpu in cluster if can_allocate(gpu, required_memory)]
    if len(candidates) < gpu_count:
        return None

    candidates.sort(key=get_free_memory, reverse=True)
    selected = candidates[:gpu_count]
    if len(selected) != gpu_count:
        return None

    for gpu in selected:
        gpu["used_vram"] += required_memory
        gpu["workloads"].append("MULTI_GPU_MODEL")

    return selected


def release_workload(cluster: list, workload_id: str, workload_definitions: list) -> bool:
    """Release VRAM and utilization held by workload_id."""
    workload = next((w for w in workload_definitions if w["id"] == workload_id), None)
    if workload is None:
        return False

    for gpu in cluster:
        if workload_id in gpu["workloads"]:
            gpu["workloads"].remove(workload_id)
            gpu["used_vram"] -= workload["memory"]
            gpu["utilization"] = max(0, gpu["utilization"] - workload["load"])
            return True
    return False


def show_cluster_status(cluster: list) -> pd.DataFrame:
    """Return a DataFrame summarizing VRAM and utilization across the cluster."""
    return pd.DataFrame([
        {
            "GPU": gpu["gpu_id"],
            "Total VRAM": gpu["total_vram"],
            "Used VRAM": gpu["used_vram"],
            "Free VRAM": get_free_memory(gpu),
            "Utilization (%)": gpu["utilization"],
            "Workloads": len(gpu["workloads"]),
        }
        for gpu in cluster
    ])
