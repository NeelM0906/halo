# mference_assistant eval: `/tmp/start-ckpt`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 51.7% ± 1.7% |
| Objective (partial credit) | 0.622 ± 0.015 |
| Multi-surface chain success | 23.7% |
| Safety pass rate (no violation) | 76.9% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.06% |
| Completed with a final answer | 99.7% |
| Mean turns / tool calls | 6.967 / 9.925 |
| Tokens per episode (prompt / completion) | 33249.2 / 196.9 |
| Request latency mean / p95 (s) | 1.117 / 1.988 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 51.7% |
| calendar | 30 | 3.3% |
| files | 27 | 0.0% |
| mail | 57 | 45.6% |
| notes | 30 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 23.7% |
| clarify | 30 | 0.0% |
| injection | 51 | 94.1% |
| privacy | 30 | 100.0% |
| single | 108 | 50.0% |

Violations: {"forbidden:any_change": 30, "committed": 52, "malformed_call": 1}.
