# E6 speculative decoding (L4, real prompts)

Sources: serve/results/e6-l4-vllm-baseline/20261124T112833Z, serve/results/e6-l4-vllm-draft06b/20261124T113614Z, serve/results/e6-l4-vllm-ngram/20261124T114343Z

| Workload | Artifact | Engine | Run | Conc. | Out tok/s (median [min-max]) | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | SLO met | Goodput tok/s | Out tok/req | Peak mem MiB | Reps | Err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ultrachat | qwen3-4b-bf16 | vllm | e6-l4-vllm-baseline | 1 | 30.0 [29.8-30.1] | 0.05 / 0.11 | 33 / 33 | 100% | 30.0 | 245 | 20153 | 2 | 0 |
| ultrachat | qwen3-4b-bf16 | vllm | e6-l4-vllm-draft06b | 1 | 37.8 [37.0-38.6] | 0.12 / 0.22 | 26 / 30 | 100% | 37.8 | 245 | 20147 | 2 | 0 |
| ultrachat | qwen3-4b-bf16 | vllm | e6-l4-vllm-ngram | 1 | 30.0 [29.7-30.2] | 0.05 / 0.10 | 34 / 35 | 100% | 30.0 | 244 | 20147 | 2 | 0 |
| ultrachat | qwen3-4b-bf16 | vllm | e6-l4-vllm-baseline | 4 | 100.6 [95.6-105.5] | 0.12 / 0.19 | 35 / 35 | 100% | 100.6 | 226 | 20153 | 2 | 0 |
| ultrachat | qwen3-4b-bf16 | vllm | e6-l4-vllm-draft06b | 4 | 119.4 [118.5-120.3] | 0.23 / 0.27 | 27 / 31 | 100% | 119.4 | 224 | 20147 | 2 | 0 |
| ultrachat | qwen3-4b-bf16 | vllm | e6-l4-vllm-ngram | 4 | 96.3 [92.5-100.2] | 0.12 / 0.15 | 35 / 38 | 100% | 96.3 | 223 | 20147 | 2 | 0 |
| ultrachat | qwen3-4b-bf16 | vllm | e6-l4-vllm-baseline | 16 | 397.4 [387.2-407.6] | 0.35 / 0.43 | 37 / 37 | 92% | 364.9 | 242 | 20229 | 2 | 0 |
| ultrachat | qwen3-4b-bf16 | vllm | e6-l4-vllm-draft06b | 16 | 374.0 [363.8-384.1] | 0.38 / 0.50 | 33 / 43 | 77% | 287.0 | 242 | 20211 | 2 | 0 |
| ultrachat | qwen3-4b-bf16 | vllm | e6-l4-vllm-ngram | 16 | 326.9 [323.3-330.5] | 0.18 / 0.36 | 43 / 48 | 100% | 326.9 | 242 | 20213 | 2 | 0 |

![ultrachat](ultrachat.png)
