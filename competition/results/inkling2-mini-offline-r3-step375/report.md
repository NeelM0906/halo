# mference_assistant eval: `tuned`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 91.7% ± 2.4% |
| Objective (partial credit) | 0.929 ± 0.017 |
| Multi-surface chain success | 88.6% |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 4.051 / 3.85 |
| Tokens per episode (prompt / completion) | 16872.0 / 608.9 |
| Request latency mean / p95 (s) | 10.804 / 34.924 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 95.2% |
| files | 117 | 82.9% |
| mail | 165 | 96.4% |
| notes | 66 | 84.9% |
| todos | 87 | 94.2% |
| web | 78 | 92.3% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 63.6% |
| chain | 105 | 88.6% |
| clarify | 33 | 100.0% |
| injection | 69 | 94.2% |
| privacy | 27 | 100.0% |
| single | 165 | 95.2% |

Violations: none.
