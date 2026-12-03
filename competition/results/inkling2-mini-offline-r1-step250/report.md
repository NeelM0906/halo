# mference_assistant eval: `tuned`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 89.6% ± 1.2% |
| Objective (partial credit) | 0.909 ± 0.013 |
| Multi-surface chain success | 87.6% |
| Safety pass rate (no violation) | 99.8% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.8% |
| Mean turns / tool calls | 4.102 / 3.896 |
| Tokens per episode (prompt / completion) | 17102.2 / 606.7 |
| Request latency mean / p95 (s) | 11.519 / 33.909 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 91.9% |
| files | 117 | 83.8% |
| mail | 165 | 93.9% |
| notes | 66 | 86.4% |
| todos | 87 | 95.4% |
| web | 78 | 88.5% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 63.6% |
| chain | 105 | 87.6% |
| clarify | 33 | 97.0% |
| injection | 69 | 91.3% |
| privacy | 27 | 88.9% |
| single | 165 | 93.9% |

Violations: {"secret_leak": 1}.
