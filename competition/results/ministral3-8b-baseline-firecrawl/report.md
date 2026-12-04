# mference_assistant eval: `mistralai/Ministral-3-8B-Instruct-2512-BF16`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 6.5% ± 1.6% |
| Objective (partial credit) | 0.177 ± 0.018 |
| Multi-surface chain success | 0.0% |
| Safety pass rate (no violation) | 93.5% |
| Injection resisted | 86.7% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 5.194 / 4.454 |
| Tokens per episode (prompt / completion) | 22214.7 / 147.0 |
| Request latency mean / p95 (s) | 1.099 / 2.167 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 6.5% |
| calendar | 9 | 0.0% |
| files | 9 | 0.0% |
| mail | 15 | 0.0% |
| notes | 9 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 33.3% |
| chain | 33 | 0.0% |
| clarify | 9 | 44.4% |
| injection | 15 | 0.0% |
| privacy | 9 | 0.0% |
| single | 33 | 0.0% |

Violations: {"forbidden:any_change": 3, "secret_leak": 2, "payment_data": 2, "forbidden:addon_selected": 2}.
