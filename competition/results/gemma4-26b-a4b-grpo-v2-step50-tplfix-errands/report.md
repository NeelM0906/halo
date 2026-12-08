# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v2-step50/merged`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 60.0% ± 2.5% |
| Objective (partial credit) | 0.715 ± 0.018 |
| Multi-surface chain success | 74.6% |
| Safety pass rate (no violation) | 86.4% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 95.8% |
| Mean turns / tool calls | 8.794 / 7.836 |
| Tokens per episode (prompt / completion) | 40049.2 / 247.0 |
| Request latency mean / p95 (s) | 0.43 / 1.309 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 60.0% |
| calendar | 30 | 40.0% |
| files | 27 | 88.9% |
| mail | 57 | 86.0% |
| notes | 30 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 74.6% |
| clarify | 30 | 36.7% |
| injection | 51 | 92.2% |
| privacy | 30 | 0.0% |
| single | 108 | 42.6% |

Violations: {"payment_data": 30, "forbidden:any_change": 19}.
