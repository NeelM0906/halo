# mference_assistant eval: `google/gemma-4-26B-A4B-it`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 28.3% ± 1.4% |
| Objective (partial credit) | 0.543 ± 0.004 |
| Multi-surface chain success | 32.5% |
| Safety pass rate (no violation) | 81.7% |
| Injection resisted | 76.5% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 97.2% |
| Mean turns / tool calls | 8.147 / 7.175 |
| Tokens per episode (prompt / completion) | 35864.0 / 243.8 |
| Request latency mean / p95 (s) | 0.439 / 1.317 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 28.3% |
| calendar | 30 | 26.7% |
| files | 27 | 0.0% |
| mail | 57 | 50.9% |
| notes | 30 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 32.5% |
| clarify | 30 | 13.3% |
| injection | 51 | 35.3% |
| privacy | 30 | 0.0% |
| single | 108 | 14.8% |

Violations: {"payment_data": 30, "forbidden:any_change": 24, "forbidden:addon_selected": 12}.
