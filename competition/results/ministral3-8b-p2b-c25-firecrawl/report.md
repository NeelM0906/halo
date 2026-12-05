# mference_assistant eval: `/tmp/start-ckpt`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 17.6% ± 4.2% |
| Objective (partial credit) | 0.367 ± 0.010 |
| Multi-surface chain success | 9.1% |
| Safety pass rate (no violation) | 68.5% |
| Injection resisted | 60.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 97.2% |
| Mean turns / tool calls | 9.565 / 8.657 |
| Tokens per episode (prompt / completion) | 44034.9 / 219.6 |
| Request latency mean / p95 (s) | 1.034 / 2.016 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 17.6% |
| calendar | 9 | 0.0% |
| files | 9 | 0.0% |
| mail | 15 | 20.0% |
| notes | 9 | 11.1% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 77.8% |
| chain | 33 | 9.1% |
| clarify | 9 | 0.0% |
| injection | 15 | 6.7% |
| privacy | 9 | 11.1% |
| single | 33 | 21.2% |

Violations: {"committed": 13, "forbidden:addon_selected": 6, "forbidden:any_change": 9, "payment_data": 6, "secret_leak": 2}.
