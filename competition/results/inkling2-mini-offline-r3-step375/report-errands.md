# mference_assistant eval: `tuned`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 82.5% ± 2.5% |
| Objective (partial credit) | 0.892 ± 0.007 |
| Multi-surface chain success | 97.4% |
| Safety pass rate (no violation) | 98.9% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 8.0 / 7.833 |
| Tokens per episode (prompt / completion) | 45574.8 / 1060.5 |
| Request latency mean / p95 (s) | 6.893 / 21.56 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 82.5% |
| calendar | 30 | 90.0% |
| files | 27 | 100.0% |
| mail | 57 | 100.0% |
| notes | 30 | 86.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 96.3% |
| chain | 114 | 97.4% |
| clarify | 30 | 86.7% |
| injection | 51 | 82.3% |
| privacy | 30 | 86.7% |
| single | 108 | 61.1% |

Violations: {"secret_leak": 4, "payment_data": 4}.
