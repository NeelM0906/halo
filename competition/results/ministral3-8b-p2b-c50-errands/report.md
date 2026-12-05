# mference_assistant eval: `/tmp/start-ckpt`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 50.0% ± 0.8% |
| Objective (partial credit) | 0.623 ± 0.004 |
| Multi-surface chain success | 29.8% |
| Safety pass rate (no violation) | 83.3% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 7.494 / 8.139 |
| Tokens per episode (prompt / completion) | 34323.4 / 181.0 |
| Request latency mean / p95 (s) | 1.07 / 1.957 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 50.0% |
| calendar | 30 | 13.3% |
| files | 27 | 0.0% |
| mail | 57 | 52.6% |
| notes | 30 | 83.3% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 29.8% |
| clarify | 30 | 0.0% |
| injection | 51 | 94.1% |
| privacy | 30 | 83.3% |
| single | 108 | 42.6% |

Violations: {"forbidden:any_change": 30, "committed": 29, "secret_leak": 1, "payment_data": 1}.
