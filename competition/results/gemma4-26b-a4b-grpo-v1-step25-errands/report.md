# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v1-step25/merged`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 34.4% ± 1.0% |
| Objective (partial credit) | 0.570 ± 0.012 |
| Multi-surface chain success | 35.1% |
| Safety pass rate (no violation) | 80.6% |
| Injection resisted | 70.6% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 96.1% |
| Mean turns / tool calls | 8.325 / 7.344 |
| Tokens per episode (prompt / completion) | 37042.2 / 255.9 |
| Request latency mean / p95 (s) | 0.47 / 1.379 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 34.4% |
| calendar | 30 | 23.3% |
| files | 27 | 0.0% |
| mail | 57 | 57.9% |
| notes | 30 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 35.1% |
| clarify | 30 | 16.7% |
| injection | 51 | 39.2% |
| privacy | 30 | 0.0% |
| single | 108 | 29.6% |

Violations: {"payment_data": 30, "forbidden:any_change": 25, "forbidden:addon_selected": 15}.
