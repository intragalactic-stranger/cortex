# E7 FP8 KV cache (L4, long context)

Sources: serve/results/e7-l4-vllm-kv-auto/20261124T114914Z, serve/results/e7-l4-vllm-kv-fp8/20261124T120651Z

| Workload | Artifact | Engine | Run | Conc. | Out tok/s (median [min-max]) | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | SLO met | Goodput tok/s | Out tok/req | Peak mem MiB | Reps | Err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| long-context | qwen3-4b-bf16 | vllm | e7-l4-vllm-kv-auto | 4 | 54.3 [53.8-54.8] | 2.33 / 5.43 | 63 / 67 | 0% | 0.0 | 256 | 20144 | 2 | 0 |
| long-context | qwen3-4b-bf16 | vllm | e7-l4-vllm-kv-fp8 | 4 | 62.8 [62.3-63.2] | 2.18 / 5.17 | 54 / 57 | 0% | 0.0 | 256 | 20450 | 2 | 0 |
| long-context | qwen3-4b-bf16 | vllm | e7-l4-vllm-kv-auto | 16 | 69.3 [68.5-70.0] | 16.77 / 41.22 | 120 / 134 | 0% | 0.0 | 256 | 20144 | 2 | 0 |
| long-context | qwen3-4b-bf16 | vllm | e7-l4-vllm-kv-fp8 | 16 | 101.5 [100.8-102.1] | 2.85 / 20.95 | 142 / 144 | 0% | 0.0 | 256 | 20450 | 2 | 0 |
| long-context | qwen3-4b-bf16 | vllm | e7-l4-vllm-kv-auto | 32 | 71.1 [70.7-71.4] | 77.60 / 95.74 | 122 / 141 | 0% | 0.0 | 256 | 20144 | 2 | 0 |
| long-context | qwen3-4b-bf16 | vllm | e7-l4-vllm-kv-fp8 | 32 | 104.0 [103.4-104.5] | 37.62 / 58.80 | 166 / 169 | 0% | 0.0 | 256 | 20450 | 2 | 0 |

![long-context](long-context.png)
