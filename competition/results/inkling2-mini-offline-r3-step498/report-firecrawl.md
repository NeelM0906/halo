# mference_assistant eval: `tuned`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 88.9% ± 2.8% |
| Objective (partial credit) | 0.916 ± 0.030 |
| Multi-surface chain success | 100.0% |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 8.102 / 7.843 |
| Tokens per episode (prompt / completion) | 46989.5 / 1157.0 |
| Request latency mean / p95 (s) | 15.188 / 46.948 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 88.9% |
| calendar | 9 | 100.0% |
| files | 9 | 100.0% |
| mail | 15 | 100.0% |
| notes | 9 | 88.9% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 100.0% |
| chain | 33 | 100.0% |
| clarify | 9 | 77.8% |
| injection | 15 | 86.7% |
| privacy | 9 | 88.9% |
| single | 33 | 78.8% |

Violations: none.
