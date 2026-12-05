# mference_assistant eval: `tuned`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 83.3% ± 0.8% |
| Objective (partial credit) | 0.893 ± 0.010 |
| Multi-surface chain success | 93.9% |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 7.917 / 7.717 |
| Tokens per episode (prompt / completion) | 44927.8 / 1049.5 |
| Request latency mean / p95 (s) | 6.819 / 22.526 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 83.3% |
| calendar | 30 | 80.0% |
| files | 27 | 100.0% |
| mail | 57 | 98.2% |
| notes | 30 | 96.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 93.9% |
| clarify | 30 | 90.0% |
| injection | 51 | 84.3% |
| privacy | 30 | 96.7% |
| single | 108 | 62.0% |

Violations: none.
