# mference_assistant eval: `tuned`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 82.8% ± 1.3% |
| Objective (partial credit) | 0.891 ± 0.009 |
| Multi-surface chain success | 92.1% |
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
| browser | 360 | 82.8% |
| calendar | 30 | 76.7% |
| files | 27 | 100.0% |
| mail | 57 | 96.5% |
| notes | 30 | 96.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 92.1% |
| clarify | 30 | 90.0% |
| injection | 51 | 84.3% |
| privacy | 30 | 96.7% |
| single | 108 | 62.0% |

Violations: none.
