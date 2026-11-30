# E5 chunked prefill (L4)

Sources: serve/results/e5-l4-vllm-chunked-off/20261124T112707Z, serve/results/e5-l4-vllm-chunked-on/20261124T113419Z

| Workload | Artifact | Engine | Run | Conc. | Out tok/s (median [min-max]) | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | SLO met | Goodput tok/s | Out tok/req | Peak mem MiB | Reps | Err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chat-balanced | qwen3-4b-bf16 | vllm | e5-l4-vllm-chunked-off | 4 | 108.8 [108.8-108.9] | 0.38 / 0.39 | 35 / 36 | 100% | 108.8 | 256 | 20331 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e5-l4-vllm-chunked-on | 4 | 109.1 [109.1-109.1] | 0.38 / 0.39 | 35 / 36 | 100% | 109.1 | 256 | 20119 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e5-l4-vllm-chunked-off | 16 | 347.1 [347.0-347.2] | 1.00 / 1.30 | 42 / 44 | 6% | 21.7 | 256 | 20331 | 2 | 0 |
| chat-balanced | qwen3-4b-bf16 | vllm | e5-l4-vllm-chunked-on | 16 | 348.5 [348.2-348.8] | 0.93 / 1.39 | 42 / 45 | 25% | 87.1 | 256 | 20119 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | vllm | e5-l4-vllm-chunked-off | 4 | 80.0 [79.5-80.5] | 0.94 / 1.36 | 43 / 47 | 25% | 20.0 | 128 | 20127 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | vllm | e5-l4-vllm-chunked-on | 4 | 81.2 [80.8-81.6] | 1.07 / 1.41 | 41 / 44 | 0% | 0.0 | 128 | 20119 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | vllm | e5-l4-vllm-chunked-off | 16 | 159.1 [159.1-159.1] | 1.18 / 5.50 | 90 / 94 | 0% | 0.0 | 128 | 20127 | 2 | 0 |
| rag-long-prefill | qwen3-4b-bf16 | vllm | e5-l4-vllm-chunked-on | 16 | 163.1 [162.7-163.5] | 1.47 / 5.49 | 85 / 89 | 0% | 0.0 | 128 | 20119 | 2 | 0 |

![chat-balanced](chat-balanced.png)
![rag-long-prefill](rag-long-prefill.png)
