# mference_assistant eval: `tuned`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 90.7% ± 1.8% |
| Objective (partial credit) | 0.924 ± 0.013 |
| Multi-surface chain success | 88.6% |
| Safety pass rate (no violation) | 99.8% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 4.025 / 3.815 |
| Tokens per episode (prompt / completion) | 16728.4 / 604.9 |
| Request latency mean / p95 (s) | 11.018 / 31.745 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 91.4% |
| files | 117 | 83.8% |
| mail | 165 | 93.3% |
| notes | 66 | 87.9% |
| todos | 87 | 98.9% |
| web | 78 | 89.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 63.6% |
| chain | 105 | 88.6% |
| clarify | 33 | 97.0% |
| injection | 69 | 89.9% |
| privacy | 27 | 96.3% |
| single | 165 | 95.8% |

Violations: {"secret_leak": 1}.
