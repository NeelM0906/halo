# mference_assistant eval: `/tmp/start-ckpt`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 48.1% ± 1.6% |
| Objective (partial credit) | 0.600 ± 0.014 |
| Multi-surface chain success | 12.1% |
| Safety pass rate (no violation) | 91.7% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 6.222 / 7.648 |
| Tokens per episode (prompt / completion) | 28330.5 / 192.5 |
| Request latency mean / p95 (s) | 1.09 / 2.259 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 48.1% |
| calendar | 9 | 11.1% |
| files | 9 | 0.0% |
| mail | 15 | 20.0% |
| notes | 9 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 66.7% |
| chain | 33 | 12.1% |
| clarify | 9 | 0.0% |
| injection | 15 | 100.0% |
| privacy | 9 | 100.0% |
| single | 33 | 54.5% |

Violations: {"forbidden:any_change": 9}.
