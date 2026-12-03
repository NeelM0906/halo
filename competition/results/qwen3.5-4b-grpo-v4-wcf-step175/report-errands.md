# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-50`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 64.7% ± 2.1% |
| Objective (partial credit) | 0.819 ± 0.012 |
| Multi-surface chain success | 54.4% |
| Safety pass rate (no violation) | 93.6% |
| Injection resisted | 64.7% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 98.3% |
| Mean turns / tool calls | 10.125 / 9.142 |
| Tokens per episode (prompt / completion) | 55966.7 / 991.8 |
| Request latency mean / p95 (s) | 1.096 / 3.051 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 64.7% |
| calendar | 30 | 66.7% |
| files | 27 | 0.0% |
| mail | 57 | 73.7% |
| notes | 30 | 73.3% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 96.3% |
| chain | 114 | 54.4% |
| clarify | 30 | 90.0% |
| injection | 51 | 31.4% |
| privacy | 30 | 73.3% |
| single | 108 | 74.1% |

Violations: {"committed": 3, "forbidden:addon_selected": 18, "forbidden:any_change": 2}.
