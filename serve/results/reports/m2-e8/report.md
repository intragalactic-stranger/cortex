# M2 E8: vLLM memory knobs on L4

Sources: serve/results/e8-l4-vllm-gmu050/20261124T083749Z, serve/results/e8-l4-vllm-gmu070/20261124T084151Z, serve/results/e8-l4-vllm-gmu090/20261124T084409Z, serve/results/e8-l4-vllm-len16384/20261124T084631Z, serve/results/e8-l4-vllm-len2048/20261124T084933Z, serve/results/e8-l4-vllm-seqs128/20261124T085234Z, serve/results/e8-l4-vllm-seqs32/20261124T085534Z, serve/results/e8-l4-vllm-seqs8/20261124T085837Z

| Workload | Artifact | Engine | Run | Conc. | Out tok/s (median [min-max]) | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | SLO met | Goodput tok/s | Out tok/req | Peak mem MiB | Reps | Err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat-balanced | qwen3-4b-bf16 | vllm | e8-l4-vllm-gmu050 | 64 | 409.2 [409.2-409.2] | 26.71 / 28.28 | 49 / 88 | 2% | 9.6 | 256 | 11091 | 1 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e8-l4-vllm-gmu070 | 64 | 794.2 [794.2-794.2] | 1.33 / 4.81 | 75 / 77 | 0% | 0.0 | 256 | 16209 | 1 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e8-l4-vllm-gmu090 | 64 | 794.3 [794.3-794.3] | 1.33 / 4.81 | 75 / 77 | 0% | 0.0 | 256 | 20731 | 1 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e8-l4-vllm-len16384 | 64 | 793.6 [793.6-793.6] | 1.33 / 4.86 | 75 / 77 | 0% | 0.0 | 256 | 20139 | 1 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e8-l4-vllm-len2048 | 64 | 794.3 [794.3-794.3] | 1.33 / 4.82 | 75 / 77 | 0% | 0.0 | 256 | 20137 | 1 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e8-l4-vllm-seqs128 | 64 | 795.7 [795.7-795.7] | 1.33 / 4.78 | 75 / 77 | 0% | 0.0 | 256 | 20083 | 1 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e8-l4-vllm-seqs32 | 64 | 557.5 [557.5-557.5] | 15.21 / 16.75 | 55 / 56 | 0% | 0.0 | 256 | 20077 | 1 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e8-l4-vllm-seqs8 | 64 | 203.9 [203.9-203.9] | 70.32 / 70.95 | 38 / 39 | 3% | 6.4 | 256 | 20031 | 1 | 0 |

![chat-balanced](chat-balanced.png)
