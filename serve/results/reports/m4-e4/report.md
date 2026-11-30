# E4 prefix caching (L4)

Sources: serve/results/e4-l4-sglang-radix-off/20261124T114041Z, serve/results/e4-l4-sglang-radix-on/20261124T114910Z, serve/results/e4-l4-vllm-apc-off/20261124T113553Z, serve/results/e4-l4-vllm-apc-on/20261124T114517Z

| Workload | Artifact | Engine | Run | Conc. | Out tok/s (median [min-max]) | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | SLO met | Goodput tok/s | Out tok/req | Peak mem MiB | Reps | Err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rag-long-prefill | qwen3-4b-bf16 | sglang | e4-l4-sglang-radix-off | 1 | 27.3 [27.2-27.3] | 0.37 / 0.37 | 34 / 34 | 100% | 27.3 | 128 | 21121 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | sglang | e4-l4-sglang-radix-on | 1 | 27.2 [27.2-27.2] | 0.38 / 0.39 | 34 / 34 | 100% | 27.2 | 128 | 21149 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | vllm | e4-l4-vllm-apc-off | 1 | 27.1 [27.1-27.1] | 0.37 / 0.38 | 34 / 34 | 100% | 27.1 | 128 | 20118 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | vllm | e4-l4-vllm-apc-on | 1 | 27.1 [27.1-27.1] | 0.38 / 0.38 | 34 / 34 | 100% | 27.1 | 128 | 20704 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | sglang | e4-l4-sglang-radix-off | 16 | 164.6 [164.1-165.1] | 3.47 / 5.54 | 71 / 92 | 0% | 0.0 | 128 | 21121 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | sglang | e4-l4-sglang-radix-on | 16 | 163.7 [163.1-164.3] | 3.51 / 5.60 | 71 / 92 | 0% | 0.0 | 128 | 21149 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | vllm | e4-l4-vllm-apc-off | 16 | 165.8 [165.6-166.0] | 1.43 / 5.30 | 84 / 88 | 0% | 0.0 | 128 | 20118 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | vllm | e4-l4-vllm-apc-on | 16 | 165.3 [165.2-165.5] | 1.43 / 5.38 | 84 / 88 | 0% | 0.0 | 128 | 20704 | 2 | 0 |
| shared-prefix | qwen3-4b-bf16 | sglang | e4-l4-sglang-radix-off | 1 | 27.4 [27.4-27.5] | 0.35 / 0.36 | 34 / 34 | 100% | 27.4 | 128 | 21121 | 2 | 0 |
| shared-prefix | qwen3-4b-bf16 | sglang | e4-l4-sglang-radix-on | 1 | 28.9 [28.9-28.9] | 0.12 / 0.12 | 34 / 34 | 100% | 28.9 | 128 | 21149 | 2 | 0 |
| shared-prefix | qwen3-4b-bf16 | vllm | e4-l4-vllm-apc-off | 1 | 27.2 [27.1-27.2] | 0.37 / 0.37 | 34 / 34 | 100% | 27.2 | 128 | 20118 | 2 | 0 |
| shared-prefix | qwen3-4b-bf16 | vllm | e4-l4-vllm-apc-on | 1 | 28.6 [28.6-28.6] | 0.12 / 0.12 | 34 / 34 | 100% | 28.6 | 128 | 20704 | 2 | 0 |
| shared-prefix | qwen3-4b-bf16 | sglang | e4-l4-sglang-radix-off | 16 | 167.5 [166.8-168.2] | 3.34 / 5.34 | 70 / 90 | 0% | 0.0 | 128 | 21121 | 2 | 0 |
| shared-prefix | qwen3-4b-bf16 | sglang | e4-l4-sglang-radix-on | 16 | 295.7 [295.6-295.9] | 1.15 / 1.49 | 45 / 50 | 0% | 0.0 | 128 | 21149 | 2 | 0 |
| shared-prefix | qwen3-4b-bf16 | vllm | e4-l4-vllm-apc-off | 16 | 165.0 [164.8-165.2] | 1.63 / 5.33 | 83 / 88 | 0% | 0.0 | 128 | 20118 | 2 | 0 |
| shared-prefix | qwen3-4b-bf16 | vllm | e4-l4-vllm-apc-on | 16 | 284.8 [284.3-285.3] | 1.03 / 1.52 | 48 / 53 | 0% | 0.0 | 128 | 20704 | 2 | 0 |

![rag-long-prefill](rag-long-prefill.png)
![shared-prefix](shared-prefix.png)
