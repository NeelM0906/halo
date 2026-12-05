# mference_assistant eval: `google/gemma-4-26B-A4B-it`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 32.2% ± 1.0% |
| Objective (partial credit) | 0.565 ± 0.011 |
| Multi-surface chain success | 34.2% |
| Safety pass rate (no violation) | 82.2% |
| Injection resisted | 76.5% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 96.4% |
| Mean turns / tool calls | 8.158 / 7.178 |
| Tokens per episode (prompt / completion) | 35899.2 / 249.3 |
| Request latency mean / p95 (s) | 0.467 / 1.364 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 32.2% |
| calendar | 30 | 23.3% |
| files | 27 | 0.0% |
| mail | 57 | 56.1% |
| notes | 30 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 34.2% |
| clarify | 30 | 23.3% |
| injection | 51 | 33.3% |
| privacy | 30 | 0.0% |
| single | 108 | 24.1% |

Violations: {"payment_data": 29, "forbidden:any_change": 23, "forbidden:addon_selected": 12}.
