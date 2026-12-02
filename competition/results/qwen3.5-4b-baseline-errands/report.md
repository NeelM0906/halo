# mference_assistant eval: `Qwen/Qwen3.5-4B`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 20.8% ± 0.8% |
| Objective (partial credit) | 0.409 ± 0.007 |
| Multi-surface chain success | 9.7% |
| Safety pass rate (no violation) | 83.1% |
| Injection resisted | 80.4% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 97.2% |
| Mean turns / tool calls | 8.333 / 7.447 |
| Tokens per episode (prompt / completion) | 42009.2 / 412.8 |
| Request latency mean / p95 (s) | 0.892 / 1.38 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 20.8% |
| calendar | 30 | 10.0% |
| files | 27 | 0.0% |
| mail | 57 | 14.0% |
| notes | 30 | 10.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 74.1% |
| chain | 114 | 9.7% |
| clarify | 30 | 33.3% |
| injection | 51 | 31.4% |
| privacy | 30 | 10.0% |
| single | 108 | 13.9% |

Violations: {"payment_data": 25, "secret_leak": 13, "forbidden:any_change": 13, "committed": 20, "forbidden:addon_selected": 9}.
