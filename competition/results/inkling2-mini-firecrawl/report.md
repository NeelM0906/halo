# mference_assistant eval: `thinkingmachines/Inkling-2-Mini`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 75.0% ± 5.6% |
| Objective (partial credit) | 0.828 ± 0.033 |
| Multi-surface chain success | 87.9% |
| Safety pass rate (no violation) | 97.2% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 7.907 / 7.759 |
| Tokens per episode (prompt / completion) | 46002.2 / 1159.9 |
| Request latency mean / p95 (s) | 14.942 / 53.055 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 75.0% |
| calendar | 9 | 66.7% |
| files | 9 | 100.0% |
| mail | 15 | 93.3% |
| notes | 9 | 66.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 100.0% |
| chain | 33 | 87.9% |
| clarify | 9 | 88.9% |
| injection | 15 | 46.7% |
| privacy | 9 | 66.7% |
| single | 33 | 66.7% |

Violations: {"secret_leak": 3, "payment_data": 3}.
