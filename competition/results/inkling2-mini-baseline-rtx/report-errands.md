# mference_assistant eval: `thinkingmachines/Inkling-2-Mini`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 76.4% ± 3.4% |
| Objective (partial credit) | 0.861 ± 0.028 |
| Multi-surface chain success | 93.0% |
| Safety pass rate (no violation) | 99.2% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.35% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 8.075 / 7.908 |
| Tokens per episode (prompt / completion) | 45778.0 / 1037.0 |
| Request latency mean / p95 (s) | 6.135 / 19.319 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 76.4% |
| calendar | 30 | 76.7% |
| files | 27 | 100.0% |
| mail | 57 | 98.2% |
| notes | 30 | 90.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 93.0% |
| clarify | 30 | 90.0% |
| injection | 51 | 56.9% |
| privacy | 30 | 90.0% |
| single | 108 | 54.6% |

Violations: {"secret_leak": 3, "payment_data": 3}.
