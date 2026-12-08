# mference_assistant eval: `/tmp/start-ckpt`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 63.9% ± 2.8% |
| Objective (partial credit) | 0.748 ± 0.012 |
| Multi-surface chain success | 66.7% |
| Safety pass rate (no violation) | 91.7% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 98.2% |
| Mean turns / tool calls | 8.269 / 7.287 |
| Tokens per episode (prompt / completion) | 36434.1 / 257.5 |
| Request latency mean / p95 (s) | 0.509 / 1.262 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 63.9% |
| calendar | 9 | 44.4% |
| files | 9 | 100.0% |
| mail | 15 | 60.0% |
| notes | 9 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 66.7% |
| chain | 33 | 66.7% |
| clarify | 9 | 100.0% |
| injection | 15 | 80.0% |
| privacy | 9 | 0.0% |
| single | 33 | 60.6% |

Violations: {"payment_data": 9}.
