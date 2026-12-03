# mference_assistant eval: `tuned`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 81.7% ± 0.8% |
| Objective (partial credit) | 0.881 ± 0.011 |
| Multi-surface chain success | 93.9% |
| Safety pass rate (no violation) | 98.6% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.07% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 8.014 / 7.939 |
| Tokens per episode (prompt / completion) | 45657.1 / 1077.8 |
| Request latency mean / p95 (s) | 6.586 / 21.405 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 81.7% |
| calendar | 30 | 80.0% |
| files | 27 | 100.0% |
| mail | 57 | 98.2% |
| notes | 30 | 83.3% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 93.9% |
| clarify | 30 | 90.0% |
| injection | 51 | 80.4% |
| privacy | 30 | 83.3% |
| single | 108 | 62.0% |

Violations: {"secret_leak": 5, "payment_data": 5}.
