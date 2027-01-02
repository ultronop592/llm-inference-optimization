"""GPU bin-packing placement algorithms: First-Fit, Best-Fit, and Worst-Fit."""

from cluster import can_allocate, get_free_memory


def first_fit(cluster: list, required_memory: int):
    """Select the first GPU with sufficient free VRAM."""
    for gpu in cluster:
        if can_allocate(gpu, required_memory):
            return gpu
    return None


def best_fit(cluster: list, required_memory: int):
    """Select the GPU that leaves the least leftover free VRAM."""
    candidates = [gpu for gpu in cluster if can_allocate(gpu, required_memory)]
    if not candidates:
        return None
    return min(candidates, key=lambda gpu: get_free_memory(gpu) - required_memory)


def worst_fit(cluster: list, required_memory: int):
    """Select the GPU with the most free VRAM."""
    candidates = [gpu for gpu in cluster if can_allocate(gpu, required_memory)]
    if not candidates:
        return None
    return max(candidates, key=get_free_memory)


ALGORITHMS = {
    "first_fit": first_fit,
    "best_fit": best_fit,
    "worst_fit": worst_fit,
}
