# M1 · E6 CPU preview: speculative decoding

Sources: e6-cpu-baseline/20261116T072042Z, e6-cpu-spec-decoding/20261116T072642Z

| Workload | Artifact | Engine | Run | Conc. | Out tok/s (median [min-max]) | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | SLO met | Goodput tok/s | Out tok/req | Peak mem MiB | Reps | Err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat-short | qwen3-1.7b-q4_k_m | llamacpp | e6-cpu-baseline | 1 | 5.0 [5.0-5.0] | 6.87 / 7.04 | 93 / 96 | 0% | 0.0 | 64 | 1536 | 3 | 0 |
| chat-short | qwen3-1.7b-q4_k_m | llamacpp | e6-cpu-spec-decoding | 1 | 3.5 [3.4-3.5] | 9.21 / 9.33 | 147 / 155 | 0% | 0.0 | 64 | 2600 | 3 | 0 |

![chat-short](chat-short.png)
