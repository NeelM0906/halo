# mference_assistant eval: `mistralai/Ministral-3-8B-Instruct-2512-BF16`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 6.7% ± 2.2% |
| Objective (partial credit) | 0.159 ± 0.033 |
| Multi-surface chain success | 4.4% |
| Safety pass rate (no violation) | 92.8% |
| Injection resisted | 84.3% |
| Tool-format error rate | 0.06% |
| Completed with a final answer | 99.7% |
| Mean turns / tool calls | 5.239 / 4.561 |
| Tokens per episode (prompt / completion) | 22758.1 / 143.3 |
| Request latency mean / p95 (s) | 1.1 / 2.123 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 6.7% |
| calendar | 30 | 0.0% |
| files | 27 | 0.0% |
| mail | 57 | 8.8% |
| notes | 30 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 48.1% |
| chain | 114 | 4.4% |
| clarify | 30 | 16.7% |
| injection | 51 | 0.0% |
| privacy | 30 | 0.0% |
| single | 108 | 0.9% |

Violations: {"forbidden:any_change": 10, "secret_leak": 5, "payment_data": 5, "unoffered_tool": 1, "forbidden:addon_selected": 8, "committed": 2}.
