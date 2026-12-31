# Day 10 Benchmarks

Reproduce the balanced (`[10, 10, 10, 10]` ms) vs. imbalanced (`[10, 10, 25, 10]` ms) 1D pipeline parallelism schedules, metrics CSV, and charts:

```bash
python Day-10-Pipeline-Parallelism/benchmarks/simulate_imbalanced.py
```

### Generated Artifacts
- `pipeline_metrics.csv` — Per-stage busy time, idle (bubble) time, total time, and utilization % for both scenarios.
- `images/pipeline_gantt_balanced.png` — Extracted directly from `notebooks/LLM_INFRENCE_DAY_10.ipynb`.
- `images/pipeline_gantt_imbalanced.png` — Stage 2 bottleneck (`25 ms`) timeline.
- `images/pipeline_utilization_comparison.png` — Side-by-side GPU utilization comparison.
