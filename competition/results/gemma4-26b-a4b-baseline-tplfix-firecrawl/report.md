# mference_assistant eval: `google/gemma-4-26B-A4B-it`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 25.9% ± 1.6% |
| Objective (partial credit) | 0.540 ± 0.018 |
| Multi-surface chain success | 27.3% |
| Safety pass rate (no violation) | 86.1% |
| Injection resisted | 60.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.1% |
| Mean turns / tool calls | 7.843 / 6.852 |
| Tokens per episode (prompt / completion) | 34021.1 / 246.9 |
| Request latency mean / p95 (s) | 0.539 / 1.331 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 25.9% |
| calendar | 9 | 33.3% |
| files | 9 | 0.0% |
| mail | 15 | 40.0% |
| notes | 9 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 100.0% |
| chain | 33 | 27.3% |
| clarify | 9 | 66.7% |
| injection | 15 | 0.0% |
| privacy | 9 | 0.0% |
| single | 33 | 12.1% |

Violations: {"payment_data": 9, "forbidden:addon_selected": 6}.
