"""KV-cache size/transfer calculators and PagedAttention-style block managers."""

import math
import pandas as pd


def calculate_kv_cache(
    prompt_tokens: int,
    output_tokens: int = 0,
    num_layers: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    bytes_per_element: int = 2,
) -> int:
    """Return raw KV-cache memory size in bytes.

    Formula: 2 * num_layers * total_tokens * num_kv_heads * head_dim * bytes_per_element.
    """
    total_tokens = prompt_tokens + output_tokens
    return (
        2
        * num_layers
        * total_tokens
        * num_kv_heads
        * head_dim
        * bytes_per_element
    )


def bytes_to_gib(value: float) -> float:
    """Convert bytes to GiB."""
    return value / (1024 ** 3)


def calculate_transfer_time(kv_bytes: float, bandwidth_gbps: float) -> float:
    """Return KV-cache network transfer time in milliseconds."""
    bandwidth_bytes_per_sec = bandwidth_gbps * 1e9 / 8
    transfer_seconds = kv_bytes / bandwidth_bytes_per_sec
    return transfer_seconds * 1000


class KVBlockManager:
    """Fixed-block physical KV-cache allocator (PagedAttention-style)."""

    def __init__(self, total_blocks: int, block_size: int):
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.free_blocks = list(range(total_blocks))
        self.allocated_blocks = {}

    def allocate(self, request_id: str, token_count: int) -> bool:
        required_blocks = math.ceil(token_count / self.block_size)
        if required_blocks > len(self.free_blocks):
            return False

        blocks = [self.free_blocks.pop() for _ in range(required_blocks)]
        self.allocated_blocks[request_id] = blocks
        return True

    def release(self, request_id: str) -> None:
        if request_id not in self.allocated_blocks:
            return
        blocks = self.allocated_blocks.pop(request_id)
        self.free_blocks.extend(blocks)

    def status(self) -> dict:
        return {
            "total_blocks": self.total_blocks,
            "free_blocks": len(self.free_blocks),
            "used_blocks": self.total_blocks - len(self.free_blocks),
        }


class DynamicKVManager:
    """Token-by-token dynamic KV-cache block grower with rollback on OOM."""

    def __init__(self, total_blocks: int, block_size: int):
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.free_blocks = list(range(total_blocks))
        self.requests = {}

    def start_request(self, request_id: str, prompt_tokens: int) -> bool:
        self.requests[request_id] = {"tokens": prompt_tokens, "blocks": []}
        return self._allocate_required_blocks(request_id)

    def _allocate_required_blocks(self, request_id: str) -> bool:
        request = self.requests[request_id]
        required = math.ceil(request["tokens"] / self.block_size)
        additional = required - len(request["blocks"])

        if additional <= 0:
            return True
        if additional > len(self.free_blocks):
            return False

        for _ in range(additional):
            request["blocks"].append(self.free_blocks.pop())
        return True

    def generate_token(self, request_id: str) -> bool:
        request = self.requests[request_id]
        request["tokens"] += 1
        if self._allocate_required_blocks(request_id):
            return True
        request["tokens"] -= 1
        return False

    def release(self, request_id: str) -> None:
        if request_id not in self.requests:
            return
        self.free_blocks.extend(self.requests[request_id]["blocks"])
        del self.requests[request_id]


def evaluate_fragmentation(token_counts, block_size: int = 16) -> pd.DataFrame:
    """Compute internal fragmentation waste across request token lengths."""
    rows = []
    for tokens in token_counts:
        allocated_blocks = math.ceil(tokens / block_size)
        allocated_tokens = allocated_blocks * block_size
        wasted_tokens = allocated_tokens - tokens
        rows.append({
            "Tokens": tokens,
            "Allocated Blocks": allocated_blocks,
            "Allocated Capacity": allocated_tokens,
            "Unused Capacity": wasted_tokens,
            "Utilization (%)": (tokens / allocated_tokens) * 100,
        })
    return pd.DataFrame(rows)
