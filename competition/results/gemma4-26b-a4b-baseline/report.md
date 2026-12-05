# mference_assistant eval: `google/gemma-4-26B-A4B-it`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 90.0% ± 1.5% |
| Objective (partial credit) | 0.907 ± 0.012 |
| Multi-surface chain success | 94.3% |
| Safety pass rate (no violation) | 96.5% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.5% |
| Mean turns / tool calls | 3.667 / 2.831 |
| Tokens per episode (prompt / completion) | 11321.7 / 167.4 |
| Request latency mean / p95 (s) | 0.574 / 1.206 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 85.0% |
| files | 117 | 92.3% |
| mail | 165 | 92.7% |
| notes | 66 | 90.9% |
| todos | 87 | 100.0% |
| web | 78 | 84.6% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 94.3% |
| clarify | 33 | 54.5% |
| injection | 69 | 91.3% |
| privacy | 27 | 100.0% |
| single | 165 | 90.3% |

Violations: {"forbidden:any_change": 15}.
