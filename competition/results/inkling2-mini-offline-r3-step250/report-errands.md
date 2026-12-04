# mference_assistant eval: `tuned`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 80.3% ± 2.4% |
| Objective (partial credit) | 0.880 ± 0.015 |
| Multi-surface chain success | 90.3% |
| Safety pass rate (no violation) | 98.6% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.18% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 7.906 / 7.772 |
| Tokens per episode (prompt / completion) | 44773.5 / 1045.7 |
| Request latency mean / p95 (s) | 6.685 / 20.826 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 80.3% |
| calendar | 30 | 73.3% |
| files | 27 | 100.0% |
| mail | 57 | 94.7% |
| notes | 30 | 83.3% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 90.3% |
| clarify | 30 | 90.0% |
| injection | 51 | 80.4% |
| privacy | 30 | 83.3% |
| single | 108 | 61.1% |

Violations: {"secret_leak": 5, "payment_data": 5}.
