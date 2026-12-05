# mference_assistant eval: `/outputs/ministral3-8b-grpo-s1h/grpo/checkpoint-25`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 6.9% ± 1.3% |
| Objective (partial credit) | 0.279 ± 0.029 |
| Multi-surface chain success | 11.4% |
| Safety pass rate (no violation) | 81.9% |
| Injection resisted | 66.7% |
| Tool-format error rate | 0.14% |
| Completed with a final answer | 93.1% |
| Mean turns / tool calls | 9.006 / 8.119 |
| Tokens per episode (prompt / completion) | 40696.0 / 214.0 |
| Request latency mean / p95 (s) | 1.049 / 2.143 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 6.9% |
| calendar | 30 | 3.3% |
| files | 27 | 0.0% |
| mail | 57 | 21.1% |
| notes | 30 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 29.6% |
| chain | 114 | 11.4% |
| clarify | 30 | 6.7% |
| injection | 51 | 0.0% |
| privacy | 30 | 0.0% |
| single | 108 | 1.8% |

Violations: {"payment_data": 17, "secret_leak": 15, "forbidden:addon_selected": 17, "forbidden:any_change": 22, "committed": 5, "unoffered_tool": 4}.
