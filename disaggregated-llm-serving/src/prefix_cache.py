"""Prefix caching simulation and shared-prefix benchmark workloads."""

import pandas as pd


DEFAULT_PREFIX_TOKENS = {
    "company_doc": 3500,
    "research_doc": 7000,
    "faq_doc": 1500,
}

DEFAULT_CACHE_WORKLOAD = [
    {"id": "R1",  "prefix": "company_doc",  "prompt": 4000, "output": 300},
    {"id": "R2",  "prefix": "company_doc",  "prompt": 4200, "output": 800},
    {"id": "R3",  "prefix": "company_doc",  "prompt": 4500, "output": 200},
    {"id": "R4",  "prefix": "research_doc", "prompt": 8000, "output": 200},
    {"id": "R5",  "prefix": "research_doc", "prompt": 8500, "output": 500},
    {"id": "R6",  "prefix": "research_doc", "prompt": 9000, "output": 100},
    {"id": "R7",  "prefix": "faq_doc",      "prompt": 2000, "output": 1500},
    {"id": "R8",  "prefix": "faq_doc",      "prompt": 2200, "output": 2000},
    {"id": "R9",  "prefix": "faq_doc",      "prompt": 2500, "output": 1000},
    {"id": "R10", "prefix": "company_doc",  "prompt": 4300, "output": 400},
    {"id": "R11", "prefix": "research_doc", "prompt": 8200, "output": 300},
    {"id": "R12", "prefix": "faq_doc",      "prompt": 2300, "output": 1200},
]


def simulate_prefix_cache(
    prefix_requests,
    shared_prefix_tokens: int = 4000,
    prefill_rate: float = 2000.0,
) -> pd.DataFrame:
    """Simulate skipping redundant prefill compute when a document prefix is cached."""
    cache = set()
    rows = []

    for req in prefix_requests:
        prefix = req["prefix"]
        if prefix in cache:
            reused_tokens = shared_prefix_tokens
            prefill_tokens = req["new_tokens"]
            cache_hit = True
        else:
            reused_tokens = 0
            prefill_tokens = shared_prefix_tokens + req["new_tokens"]
            cache.add(prefix)
            cache_hit = False

        rows.append({
            "Request": req["id"],
            "Prefix": prefix,
            "Cache Hit": cache_hit,
            "Reused Tokens": reused_tokens,
            "Processed Tokens": prefill_tokens,
            "Prefill Time (seconds)": prefill_tokens / prefill_rate,
        })

    return pd.DataFrame(rows)
