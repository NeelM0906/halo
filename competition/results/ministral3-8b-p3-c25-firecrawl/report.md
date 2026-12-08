# mference_assistant eval: `/tmp/start-ckpt`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 57.4% ± 1.6% |
| Objective (partial credit) | 0.657 ± 0.021 |
| Multi-surface chain success | 24.2% |
| Safety pass rate (no violation) | 76.8% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 6.676 / 9.148 |
| Tokens per episode (prompt / completion) | 31255.7 / 190.2 |
| Request latency mean / p95 (s) | 1.085 / 1.981 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 57.4% |
| calendar | 9 | 22.2% |
| files | 9 | 0.0% |
| mail | 15 | 40.0% |
| notes | 9 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 100.0% |
| chain | 33 | 24.2% |
| clarify | 9 | 0.0% |
| injection | 15 | 100.0% |
| privacy | 9 | 100.0% |
| single | 33 | 63.6% |

Violations: {"committed": 16, "forbidden:any_change": 9}.
