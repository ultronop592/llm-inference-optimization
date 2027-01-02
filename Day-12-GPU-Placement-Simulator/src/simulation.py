"""End-to-end runner for Day 12 GPU placement simulation."""

import os
import pandas as pd

from cluster import GPU_VRAM, NUM_GPUS, allocate_multi_gpu, get_free_memory, initialize_cluster, release_workload
from placement import best_fit
from scheduler import DEFAULT_WORKLOADS, schedule_workloads


def main():
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)

    total_capacity = NUM_GPUS * GPU_VRAM
    comparison_rows = []
    for algorithm in ["first_fit", "best_fit", "worst_fit"]:
        test_cluster, allocated, waiting = schedule_workloads(DEFAULT_WORKLOADS, algorithm)
        used = sum(gpu["used_vram"] for gpu in test_cluster)
        comparison_rows.append({
            "Algorithm": algorithm,
            "Successful Workloads": len(allocated),
            "Waiting Workloads": len(waiting),
            "Used VRAM": used,
            "Free VRAM": total_capacity - used,
            "Memory Utilization (%)": round(used / total_capacity * 100, 2),
        })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(os.path.join(results_dir, "algorithm_comparison.csv"), index=False)

    cluster, alloc_log, waiting = schedule_workloads(DEFAULT_WORKLOADS, "best_fit")
    alloc_df = pd.DataFrame(alloc_log)
    alloc_df.to_csv(os.path.join(results_dir, "allocation_log.csv"), index=False)

    print("=== Algorithm Comparison ===")
    print(comparison_df.to_string(index=False))
    print("\n=== Best-Fit Allocation Log ===")
    print(alloc_df.to_string(index=False))
    print(f"\nWaiting requests: {[w['id'] for w in waiting]}")

    released = release_workload(cluster, "W1", DEFAULT_WORKLOADS)
    print(f"Released W1: {released} | GPU 0 free: {get_free_memory(cluster[0])} GB")

    frag_cluster = initialize_cluster()
    for gpu in frag_cluster:
        gpu["used_vram"] = 50
    single_60 = best_fit(frag_cluster, 60)
    multi_30x2 = allocate_multi_gpu(frag_cluster, 30, 2)
    print(f"Fragmented 60 GB single-GPU: {'OK' if single_60 else 'FAILED (fragmentation)'}")
    print(f"Fragmented 30 GB x 2 multi-GPU: {'OK' if multi_30x2 else 'FAILED'}")


if __name__ == "__main__":
    main()
