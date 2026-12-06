# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v2-step25/merged`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 42.6% ± 1.6% |
| Objective (partial credit) | 0.605 ± 0.012 |
| Multi-surface chain success | 30.3% |
| Safety pass rate (no violation) | 83.3% |
| Injection resisted | 80.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 93.5% |
| Mean turns / tool calls | 8.704 / 7.759 |
| Tokens per episode (prompt / completion) | 37978.9 / 311.1 |
| Request latency mean / p95 (s) | 0.571 / 1.317 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 42.6% |
| calendar | 9 | 55.6% |
| files | 9 | 0.0% |
| mail | 15 | 33.3% |
| notes | 9 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 100.0% |
| chain | 33 | 30.3% |
| clarify | 9 | 33.3% |
| injection | 15 | 80.0% |
| privacy | 9 | 0.0% |
| single | 33 | 36.4% |

Violations: {"payment_data": 9, "forbidden:addon_selected": 3, "forbidden:any_change": 6}.
