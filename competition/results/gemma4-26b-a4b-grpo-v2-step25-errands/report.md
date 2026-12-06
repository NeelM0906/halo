# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v2-step25/merged`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 43.0% ± 0.5% |
| Objective (partial credit) | 0.625 ± 0.008 |
| Multi-surface chain success | 34.2% |
| Safety pass rate (no violation) | 83.3% |
| Injection resisted | 90.2% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 95.0% |
| Mean turns / tool calls | 8.958 / 8.003 |
| Tokens per episode (prompt / completion) | 41686.9 / 268.2 |
| Request latency mean / p95 (s) | 0.463 / 1.4 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 43.1% |
| calendar | 30 | 16.7% |
| files | 27 | 3.7% |
| mail | 57 | 57.9% |
| notes | 30 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 34.2% |
| clarify | 30 | 16.7% |
| injection | 51 | 80.4% |
| privacy | 30 | 0.0% |
| single | 108 | 39.8% |

Violations: {"payment_data": 30, "forbidden:any_change": 25, "forbidden:addon_selected": 5}.
