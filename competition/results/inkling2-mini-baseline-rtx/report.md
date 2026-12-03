# mference_assistant eval: `thinkingmachines/Inkling-2-Mini`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 89.6% ± 0.7% |
| Objective (partial credit) | 0.913 ± 0.008 |
| Multi-surface chain success | 84.8% |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 4.148 / 3.965 |
| Tokens per episode (prompt / completion) | 17306.9 / 601.2 |
| Request latency mean / p95 (s) | 10.992 / 30.271 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 92.5% |
| files | 117 | 78.6% |
| mail | 165 | 95.8% |
| notes | 66 | 78.8% |
| todos | 87 | 92.0% |
| web | 78 | 91.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 63.6% |
| chain | 105 | 84.8% |
| clarify | 33 | 100.0% |
| injection | 69 | 88.4% |
| privacy | 27 | 100.0% |
| single | 165 | 94.5% |

Violations: none.
