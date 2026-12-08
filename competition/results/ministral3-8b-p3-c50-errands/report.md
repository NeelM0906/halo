# mference_assistant eval: `/tmp/start-ckpt`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 51.4% ± 1.0% |
| Objective (partial credit) | 0.623 ± 0.018 |
| Multi-surface chain success | 13.2% |
| Safety pass rate (no violation) | 90.6% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 6.342 / 8.014 |
| Tokens per episode (prompt / completion) | 28904.1 / 195.5 |
| Request latency mean / p95 (s) | 1.134 / 2.229 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 51.4% |
| calendar | 30 | 13.3% |
| files | 27 | 0.0% |
| mail | 57 | 19.3% |
| notes | 30 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 13.2% |
| clarify | 30 | 0.0% |
| injection | 51 | 100.0% |
| privacy | 30 | 100.0% |
| single | 108 | 57.4% |

Violations: {"forbidden:any_change": 30, "committed": 4}.
