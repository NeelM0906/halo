# mference_assistant eval: `tuned`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 90.3% ± 1.8% |
| Objective (partial credit) | 0.916 ± 0.011 |
| Multi-surface chain success | 89.5% |
| Safety pass rate (no violation) | 99.3% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 4.049 / 3.907 |
| Tokens per episode (prompt / completion) | 16866.4 / 620.0 |
| Request latency mean / p95 (s) | 11.659 / 34.887 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 92.5% |
| files | 117 | 82.9% |
| mail | 165 | 93.3% |
| notes | 66 | 89.4% |
| todos | 87 | 98.9% |
| web | 78 | 89.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 66.7% |
| chain | 105 | 89.5% |
| clarify | 33 | 100.0% |
| injection | 69 | 92.8% |
| privacy | 27 | 85.2% |
| single | 165 | 93.3% |

Violations: {"secret_leak": 3}.
