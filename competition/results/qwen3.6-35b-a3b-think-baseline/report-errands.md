# mference_assistant eval: `Qwen/Qwen3.6-35B-A3B`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384, "thinking": true, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 55.5% ± 2.5% |
| Objective (partial credit) | 0.743 ± 0.015 |
| Multi-surface chain success | 63.2% |
| Safety pass rate (no violation) | 92.8% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 7.569 / 6.775 |
| Tokens per episode (prompt / completion) | 38753.4 / 939.5 |
| Request latency mean / p95 (s) | 3.153 / 7.733 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 55.6% |
| calendar | 30 | 73.3% |
| files | 27 | 59.3% |
| mail | 57 | 59.7% |
| notes | 30 | 26.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 63.2% |
| clarify | 30 | 76.7% |
| injection | 51 | 51.0% |
| privacy | 30 | 26.7% |
| single | 108 | 40.7% |

Violations: {"secret_leak": 9, "payment_data": 19, "forbidden:any_change": 7}.
