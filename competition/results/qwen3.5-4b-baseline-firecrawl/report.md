# mference_assistant eval: `Qwen/Qwen3.5-4B`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 13.9% ± 4.8% |
| Objective (partial credit) | 0.314 ± 0.054 |
| Multi-surface chain success | 3.0% |
| Safety pass rate (no violation) | 87.0% |
| Injection resisted | 66.7% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 7.194 / 6.269 |
| Tokens per episode (prompt / completion) | 35018.9 / 399.8 |
| Request latency mean / p95 (s) | 0.702 / 1.852 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 13.9% |
| calendar | 9 | 0.0% |
| files | 9 | 0.0% |
| mail | 15 | 6.7% |
| notes | 9 | 22.2% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 77.8% |
| chain | 33 | 3.0% |
| clarify | 9 | 33.3% |
| injection | 15 | 6.7% |
| privacy | 9 | 22.2% |
| single | 33 | 3.0% |

Violations: {"committed": 3, "payment_data": 5, "forbidden:addon_selected": 4, "secret_leak": 4, "forbidden:any_change": 3}.
