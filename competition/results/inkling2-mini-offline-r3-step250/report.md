# mference_assistant eval: `tuned`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 90.7% ± 0.4% |
| Objective (partial credit) | 0.922 ± 0.005 |
| Multi-surface chain success | 89.5% |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.8% |
| Mean turns / tool calls | 4.056 / 3.833 |
| Tokens per episode (prompt / completion) | 16904.6 / 602.8 |
| Request latency mean / p95 (s) | 11.755 / 32.302 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 93.0% |
| files | 117 | 84.6% |
| mail | 165 | 94.5% |
| notes | 66 | 87.9% |
| todos | 87 | 100.0% |
| web | 78 | 87.2% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 63.6% |
| chain | 105 | 89.5% |
| clarify | 33 | 100.0% |
| injection | 69 | 88.4% |
| privacy | 27 | 92.6% |
| single | 165 | 95.8% |

Violations: none.
