# mference_assistant eval: `tuned`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 77.8% ± 2.4% |
| Objective (partial credit) | 0.868 ± 0.016 |
| Multi-surface chain success | 93.0% |
| Safety pass rate (no violation) | 98.9% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.07% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 8.058 / 7.953 |
| Tokens per episode (prompt / completion) | 46036.5 / 1079.6 |
| Request latency mean / p95 (s) | 6.938 / 22.653 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 77.8% |
| calendar | 30 | 80.0% |
| files | 27 | 100.0% |
| mail | 57 | 96.5% |
| notes | 30 | 86.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 93.0% |
| clarify | 30 | 90.0% |
| injection | 51 | 70.6% |
| privacy | 30 | 86.7% |
| single | 108 | 53.7% |

Violations: {"secret_leak": 4, "payment_data": 4}.
