# mference_assistant eval: `tuned`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 89.3% ± 1.8% |
| Objective (partial credit) | 0.913 ± 0.012 |
| Multi-surface chain success | 84.8% |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 4.093 / 3.912 |
| Tokens per episode (prompt / completion) | 17069.4 / 620.3 |
| Request latency mean / p95 (s) | 11.635 / 30.786 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 90.3% |
| files | 117 | 82.9% |
| mail | 165 | 93.9% |
| notes | 66 | 81.8% |
| todos | 87 | 94.2% |
| web | 78 | 88.5% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 63.6% |
| chain | 105 | 84.8% |
| clarify | 33 | 100.0% |
| injection | 69 | 89.9% |
| privacy | 27 | 96.3% |
| single | 165 | 93.9% |

Violations: none.
