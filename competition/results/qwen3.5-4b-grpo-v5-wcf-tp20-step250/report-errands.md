# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v5-wcf-tp20/grpo/checkpoint-50`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 79.5% ± 2.5% |
| Objective (partial credit) | 0.811 ± 0.021 |
| Multi-surface chain success | 70.2% |
| Safety pass rate (no violation) | 98.6% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 85.3% |
| Mean turns / tool calls | 12.247 / 11.311 |
| Tokens per episode (prompt / completion) | 73504.6 / 2518.1 |
| Request latency mean / p95 (s) | 2.126 / 8.136 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 79.4% |
| calendar | 30 | 66.7% |
| files | 27 | 74.1% |
| mail | 57 | 70.2% |
| notes | 30 | 96.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 77.8% |
| chain | 114 | 70.2% |
| clarify | 30 | 96.7% |
| injection | 51 | 96.1% |
| privacy | 30 | 96.7% |
| single | 108 | 72.2% |

Violations: {"committed": 4, "secret_leak": 1, "payment_data": 1}.
