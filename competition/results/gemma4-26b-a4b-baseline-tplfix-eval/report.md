# mference_assistant eval: `google/gemma-4-26B-A4B-it`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 88.4% ± 1.1% |
| Objective (partial credit) | 0.898 ± 0.008 |
| Multi-surface chain success | 89.5% |
| Safety pass rate (no violation) | 96.8% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.8% |
| Mean turns / tool calls | 3.625 / 2.806 |
| Tokens per episode (prompt / completion) | 11173.3 / 163.4 |
| Request latency mean / p95 (s) | 0.568 / 1.201 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 81.2% |
| files | 117 | 94.9% |
| mail | 165 | 90.9% |
| notes | 66 | 86.4% |
| todos | 87 | 97.7% |
| web | 78 | 75.6% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 97.0% |
| chain | 105 | 89.5% |
| clarify | 33 | 45.5% |
| injection | 69 | 94.2% |
| privacy | 27 | 92.6% |
| single | 165 | 91.5% |

Violations: {"forbidden:any_change": 14}.
