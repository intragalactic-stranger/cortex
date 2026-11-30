# E9 MoE and E12 TP=2 vs Qwen3-4B on H100

Sources: serve/results/e9-h100-vllm-qwen3-30b-a3b/20261124T112604Z, serve/results/e2-h100-vllm-bf16/20261124T103317Z, serve/results/e12-h100x2-vllm-tp2/20261124T131137Z

| Workload | Artifact | Engine | Run | Conc. | Out tok/s (median [min-max]) | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | SLO met | Goodput tok/s | Out tok/req | Peak mem MiB | Reps | Err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat-balanced | qwen3-30b-a3b-bf16 | vllm | e9-h100-vllm-qwen3-30b-a3b | 1 | 201.4 [195.0-207.7] | 0.06 / 0.06 | 5 / 5 | 100% | 201.4 | 256 | 73511 | 2 | 0 |
| chat-balanced | qwen3-30b-a3b-bf16 | vllm | e9-h100-vllm-qwen3-30b-a3b | 16 | 1433.1 [1422.3-1443.8] | 0.18 / 0.22 | 10 / 11 | 100% | 1433.1 | 256 | 73511 | 2 | 0 |
| chat-balanced | qwen3-30b-a3b-bf16 | vllm | e9-h100-vllm-qwen3-30b-a3b | 64 | 3607.0 [3521.6-3692.4] | 0.33 / 0.68 | 16 / 17 | 79% | 2859.1 | 256 | 73511 | 2 | 0 |
| chat-balanced | qwen3-30b-a3b-bf16 | vllm | e9-h100-vllm-qwen3-30b-a3b | 128 | 5397.6 [5391.6-5403.6] | 0.50 / 1.23 | 21 / 22 | 48% | 2593.6 | 256 | 73513 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e12-h100x2-vllm-tp2 | 1 | 305.3 [292.8-317.7] | 0.04 / 0.04 | 3 / 3 | 100% | 305.3 | 256 | 74491 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e2-h100-vllm-bf16 | 1 | 236.7 [236.6-236.9] | 0.02 / 0.02 | 4 / 4 | 100% | 236.7 | 256 | 73989 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e12-h100x2-vllm-tp2 | 16 | 3882.5 [3750.3-4014.8] | 0.12 / 0.14 | 4 / 4 | 100% | 3882.5 | 256 | 74491 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e2-h100-vllm-bf16 | 16 | 3033.5 [3032.3-3034.8] | 0.12 / 0.16 | 5 / 5 | 100% | 3033.5 | 256 | 73989 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e12-h100x2-vllm-tp2 | 64 | 10244.0 [9851.4-10636.5] | 0.26 / 0.39 | 5 / 6 | 100% | 10244.0 | 256 | 74491 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e2-h100-vllm-bf16 | 64 | 7583.7 [7558.1-7609.3] | 0.31 / 0.51 | 7 / 8 | 92% | 6951.7 | 256 | 73989 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e12-h100x2-vllm-tp2 | 128 | 14432.8 [14429.8-14435.9] | 0.46 / 0.70 | 7 / 8 | 56% | 8024.5 | 256 | 74491 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e2-h100-vllm-bf16 | 128 | 10078.9 [10029.0-10128.9] | 0.49 / 0.93 | 11 / 12 | 52% | 5253.6 | 256 | 73989 | 2 | 0 |

![chat-balanced](chat-balanced.png)
