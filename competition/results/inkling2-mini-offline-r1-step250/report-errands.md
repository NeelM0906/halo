# mference_assistant eval: `tuned`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 79.4% ± 1.3% |
| Objective (partial credit) | 0.861 ± 0.011 |
| Multi-surface chain success | 92.1% |
| Safety pass rate (no violation) | 98.6% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.14% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 8.067 / 7.928 |
| Tokens per episode (prompt / completion) | 46031.8 / 1062.2 |
| Request latency mean / p95 (s) | 6.449 / 21.046 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 79.4% |
| calendar | 30 | 73.3% |
| files | 27 | 100.0% |
| mail | 57 | 98.2% |
| notes | 30 | 83.3% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 92.1% |
| clarify | 30 | 93.3% |
| injection | 51 | 70.6% |
| privacy | 30 | 83.3% |
| single | 108 | 60.2% |

Violations: {"secret_leak": 5, "payment_data": 5}.
