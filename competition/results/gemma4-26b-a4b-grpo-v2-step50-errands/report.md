# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v2-step50/merged`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 53.6% ± 2.5% |
| Objective (partial credit) | 0.677 ± 0.024 |
| Multi-surface chain success | 64.0% |
| Safety pass rate (no violation) | 86.7% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 95.6% |
| Mean turns / tool calls | 8.781 / 7.808 |
| Tokens per episode (prompt / completion) | 39738.8 / 276.5 |
| Request latency mean / p95 (s) | 0.458 / 1.33 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 53.6% |
| calendar | 30 | 20.0% |
| files | 27 | 85.2% |
| mail | 57 | 77.2% |
| notes | 30 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 64.0% |
| clarify | 30 | 40.0% |
| injection | 51 | 74.5% |
| privacy | 30 | 0.0% |
| single | 108 | 39.8% |

Violations: {"payment_data": 30, "forbidden:any_change": 18}.
