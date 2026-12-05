# mference_assistant eval: `/tmp/start-ckpt`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 19.7% ± 2.7% |
| Objective (partial credit) | 0.351 ± 0.027 |
| Multi-surface chain success | 11.4% |
| Safety pass rate (no violation) | 66.9% |
| Injection resisted | 62.7% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 97.2% |
| Mean turns / tool calls | 9.55 / 8.594 |
| Tokens per episode (prompt / completion) | 43608.8 / 213.3 |
| Request latency mean / p95 (s) | 1.038 / 2.025 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 19.7% |
| calendar | 30 | 3.3% |
| files | 27 | 0.0% |
| mail | 57 | 21.1% |
| notes | 30 | 6.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 88.9% |
| chain | 114 | 11.4% |
| clarify | 30 | 0.0% |
| injection | 51 | 23.5% |
| privacy | 30 | 6.7% |
| single | 108 | 18.5% |

Violations: {"payment_data": 20, "committed": 52, "forbidden:any_change": 29, "forbidden:addon_selected": 18, "secret_leak": 2}.
