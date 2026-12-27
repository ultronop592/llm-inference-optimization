# Day 06 — KV Memory Allocator: Simulation & Technical Report

This document details the design, implementation, and observed simulation trace for **Day 06: KV Memory Allocator** (`Day-06-KV-Memory-Allocator`), modeling PagedAttention-style block-based KV cache management.

---

## 1. Overview & Architecture

`KVCacheAllocator` implements a simplified paged KV cache manager where physical memory is divided into fixed-size blocks (`block_size=4` tokens per block):

* **Physical Block Pool (`free_blocks`, `block_data`, `ref_counts`):** Tracks free physical block IDs, token occupancy per block, and reference counts for safe sharing and reclamation.
* **Logical Request Block Tables (`requests`):** Maps each `request_id` to an ordered list of physical block IDs (`blocks`) and total token count (`tokens`), allowing non-contiguous physical allocation.
* **Dynamic Extension & Copy-on-Write (`extend`):** Fills remaining slots in the request's tail block and allocates additional blocks as tokens are generated. If the tail block is shared (`ref_counts > 1`) and partially filled, a copy-on-write (`old_block -> new_block`) is performed before appending.
* **Prefix Caching (`cache_prefix`, `attach_cached_prefix`, `evict_prefix`):** Stores complete-block prefixes (`tokens % block_size == 0`) by incrementing physical block reference counts, enabling zero-copy prefix sharing across requests (`CACHE HIT`) and deferred reclamation until both requests and cache entries release their references.

---

## 2. Simulation Trace (`num_blocks=12`, `block_size=4`, 48 Total Token Slots)

![KV Cache Allocator Lifecycle](benchmarks/images/kv_allocator_lifecycle.png)

### 2.1 Main Lifecycle Trace

| Step | Operation | Request / Cache Action | Physical Block Tables | Occupied Blocks | Free Blocks | Utilization | Free Token Slots |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `allocate("R1", 10)` | `ALLOCATED R1: [0, 1, 2]` (10 tokens) | `R1: [0, 1, 2]` (`ref=1`) | 3 / 12 | 9 | 25.00% | 36 |
| 2 | `extend("R1", 5)` | `EXTENDED R1: +5 tokens` (15 total) | `R1: [0, 1, 2, 3]` (`ref=1`) | 4 / 12 | 8 | 33.33% | 32 |
| 3 | `release("R1")` | `RELEASED R1` | *(none)* | 0 / 12 | 12 | 0.00% | 48 |
| 4 | `allocate("R2", 8)` + `cache_prefix` + `attach_cached_prefix("R3")` | `CACHE HIT: R3 reuses [4, 5]` (8 tokens) | `R2: [4, 5]`, `R3: [4, 5]`, `transformer_prefix: [4, 5]` (`ref=3` on blocks `4, 5`) | 2 / 12 | 10 | 16.67% | 40 |
| 5 | `release("R2")` | `RELEASED R2` (shared blocks retained) | `R3: [4, 5]`, `transformer_prefix: [4, 5]` (`ref=2` on blocks `4, 5`) | 2 / 12 | 10 | 16.67% | 40 |
| 6 | `extend("R3", 6)` | `EXTENDED R3: +6 tokens` (14 total) | `R3: [4, 5, 6, 7]` (`ref=2` on `4, 5`; `ref=1` on `6, 7`) | 4 / 12 | 8 | 33.33% | 32 |
| 7 | `release("R3")` | `RELEASED R3` (blocks `6, 7` freed; `4, 5` kept by cache) | `transformer_prefix: [4, 5]` (`ref=1` on `4, 5`) | 2 / 12 | 10 | 16.67% | 40 |
| 8 | `evict_prefix("transformer_prefix")` | `EVICTED CACHE: transformer_prefix` | *(none)* | 0 / 12 | 12 | 0.00% | 48 |

### 2.2 Capacity Exhaustion & Non-Contiguous Reclamation (`num_blocks=3`, `block_size=4`)

| Step | Operation | Outcome | Request Block Tables | Occupied / Total | Utilization | Free Token Slots |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: |
| 9 | `allocate("A", 8)` | `ALLOCATED A: [0, 1]` (8 tokens) | `A: [0, 1]` | 2 / 3 | 66.67% | 4 |
| 10 | `allocate("B", 8)` | `ALLOCATION FAILED: B needs 2 blocks, but only 1 are free.` | `A: [0, 1]` | 2 / 3 | 66.67% | 4 |
| 11 | `release("A")` + `allocate("B", 8)` | `RELEASED A` → `ALLOCATED B: [2, 0]` (non-contiguous reuse) | `B: [2, 0]` | 2 / 3 | 66.67% | 4 |

---

## 3. Key Takeaways

1. **Zero-Copy Prefix Sharing:** Blocks `4` and `5` reached `References: 3` (`R2`, `R3`, and `transformer_prefix`), saving 8 token slots of physical memory per additional request sharing the prefix.
2. **Safe Reference-Counted Reclamation:** Releasing `R2` (`ref: 3 → 2`) and `R3` (`ref: 2 → 1`) never prematurely freed shared prefix blocks; only `evict_prefix` (`ref: 1 → 0`) returned blocks `4` and `5` to `free_blocks`.
3. **Elimination of External Fragmentation:** After `release("A")` appended `[0, 1]` to `free_blocks` behind block `2`, `allocate("B", 8)` succeeded using non-contiguous physical blocks `[2, 0]`.
