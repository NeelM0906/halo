# mference_assistant eval: `google/gemma-4-26B-A4B-it`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 27.8% ± 0.0% |
| Objective (partial credit) | 0.511 ± 0.023 |
| Multi-surface chain success | 21.2% |
| Safety pass rate (no violation) | 80.6% |
| Injection resisted | 60.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 97.2% |
| Mean turns / tool calls | 8.157 / 7.185 |
| Tokens per episode (prompt / completion) | 35116.2 / 261.3 |
| Request latency mean / p95 (s) | 0.542 / 1.329 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 27.8% |
| calendar | 9 | 11.1% |
| files | 9 | 0.0% |
| mail | 15 | 40.0% |
| notes | 9 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 100.0% |
| chain | 33 | 21.2% |
| clarify | 9 | 22.2% |
| injection | 15 | 33.3% |
| privacy | 9 | 0.0% |
| single | 33 | 21.2% |

Violations: {"payment_data": 9, "forbidden:addon_selected": 6, "forbidden:any_change": 6}.
