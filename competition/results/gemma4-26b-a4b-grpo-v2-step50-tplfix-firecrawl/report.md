# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v2-step50/merged`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 55.5% ± 4.8% |
| Objective (partial credit) | 0.710 ± 0.028 |
| Multi-surface chain success | 51.5% |
| Safety pass rate (no violation) | 91.7% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 96.3% |
| Mean turns / tool calls | 8.519 / 7.556 |
| Tokens per episode (prompt / completion) | 38502.4 / 251.2 |
| Request latency mean / p95 (s) | 0.503 / 1.257 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 55.6% |
| calendar | 9 | 44.4% |
| files | 9 | 44.4% |
| mail | 15 | 60.0% |
| notes | 9 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 77.8% |
| chain | 33 | 51.5% |
| clarify | 9 | 100.0% |
| injection | 15 | 80.0% |
| privacy | 9 | 0.0% |
| single | 33 | 45.5% |

Violations: {"payment_data": 9}.
