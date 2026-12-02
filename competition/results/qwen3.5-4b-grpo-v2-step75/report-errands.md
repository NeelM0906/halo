# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v2/grpo/checkpoint-25`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 50.0% ± 2.2% |
| Objective (partial credit) | 0.670 ± 0.028 |
| Multi-surface chain success | 43.0% |
| Safety pass rate (no violation) | 89.4% |
| Injection resisted | 64.7% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 95.0% |
| Mean turns / tool calls | 9.983 / 10.561 |
| Tokens per episode (prompt / completion) | 55641.7 / 677.7 |
| Request latency mean / p95 (s) | 0.83 / 2.106 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 50.0% |
| calendar | 30 | 36.7% |
| files | 27 | 0.0% |
| mail | 57 | 66.7% |
| notes | 30 | 66.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 43.0% |
| clarify | 30 | 73.3% |
| injection | 51 | 29.4% |
| privacy | 30 | 66.7% |
| single | 108 | 43.5% |

Violations: {"committed": 19, "forbidden:addon_selected": 18, "forbidden:any_change": 1}.
