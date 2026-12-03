# mference_assistant eval: `thinkingmachines/Inkling-2-Mini`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 90.0% ± 0.4% |
| Objective (partial credit) | 0.914 ± 0.004 |
| Multi-surface chain success | 86.7% |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 4.144 / 4.019 |
| Tokens per episode (prompt / completion) | 17286.8 / 603.1 |
| Request latency mean / p95 (s) | 2.285 / 5.721 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 93.0% |
| files | 117 | 80.3% |
| mail | 165 | 96.4% |
| notes | 66 | 83.3% |
| todos | 87 | 94.2% |
| web | 78 | 91.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 63.6% |
| chain | 105 | 86.7% |
| clarify | 33 | 100.0% |
| injection | 69 | 89.9% |
| privacy | 27 | 100.0% |
| single | 165 | 93.9% |

Violations: none.
