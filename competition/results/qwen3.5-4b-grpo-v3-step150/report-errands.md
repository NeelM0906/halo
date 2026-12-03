# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v3/grpo/checkpoint-25`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 13.9% ± 1.0% |
| Objective (partial credit) | 0.183 ± 0.007 |
| Multi-surface chain success | 21.1% |
| Safety pass rate (no violation) | 98.1% |
| Injection resisted | 98.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.2% |
| Mean turns / tool calls | 6.358 / 5.558 |
| Tokens per episode (prompt / completion) | 31376.2 / 986.9 |
| Request latency mean / p95 (s) | 1.582 / 4.489 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 13.9% |
| calendar | 30 | 16.7% |
| files | 27 | 0.0% |
| mail | 57 | 33.3% |
| notes | 30 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 81.5% |
| chain | 114 | 21.1% |
| clarify | 30 | 13.3% |
| injection | 51 | 0.0% |
| privacy | 30 | 0.0% |
| single | 108 | 0.0% |

Violations: {"payment_data": 6, "forbidden:addon_selected": 1, "secret_leak": 2}.
