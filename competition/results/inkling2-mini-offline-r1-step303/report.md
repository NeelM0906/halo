# mference_assistant eval: `tuned`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 89.1% ± 1.1% |
| Objective (partial credit) | 0.910 ± 0.005 |
| Multi-surface chain success | 85.7% |
| Safety pass rate (no violation) | 99.5% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.8% |
| Mean turns / tool calls | 4.178 / 3.979 |
| Tokens per episode (prompt / completion) | 17463.2 / 612.6 |
| Request latency mean / p95 (s) | 11.255 / 31.421 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 90.3% |
| files | 117 | 82.0% |
| mail | 165 | 92.1% |
| notes | 66 | 81.8% |
| todos | 87 | 95.4% |
| web | 78 | 88.5% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 60.6% |
| chain | 105 | 85.7% |
| clarify | 33 | 97.0% |
| injection | 69 | 91.3% |
| privacy | 27 | 88.9% |
| single | 165 | 94.5% |

Violations: {"secret_leak": 2}.
