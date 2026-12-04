# mference_assistant eval: `tuned`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 80.3% ± 2.5% |
| Objective (partial credit) | 0.869 ± 0.020 |
| Multi-surface chain success | 91.2% |
| Safety pass rate (no violation) | 98.9% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.14% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 8.028 / 7.933 |
| Tokens per episode (prompt / completion) | 45777.8 / 1078.7 |
| Request latency mean / p95 (s) | 6.435 / 21.148 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 80.3% |
| calendar | 30 | 73.3% |
| files | 27 | 100.0% |
| mail | 57 | 96.5% |
| notes | 30 | 83.3% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 91.2% |
| clarify | 30 | 90.0% |
| injection | 51 | 76.5% |
| privacy | 30 | 83.3% |
| single | 108 | 62.0% |

Violations: {"secret_leak": 4, "payment_data": 4}.
