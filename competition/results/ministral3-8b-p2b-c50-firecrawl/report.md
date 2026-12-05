# mference_assistant eval: `/tmp/start-ckpt`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 50.0% ± 5.6% |
| Objective (partial credit) | 0.633 ± 0.032 |
| Multi-surface chain success | 24.2% |
| Safety pass rate (no violation) | 84.3% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 7.231 / 7.963 |
| Tokens per episode (prompt / completion) | 33310.8 / 183.7 |
| Request latency mean / p95 (s) | 1.065 / 1.825 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 50.0% |
| calendar | 9 | 0.0% |
| files | 9 | 0.0% |
| mail | 15 | 53.3% |
| notes | 9 | 77.8% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 88.9% |
| chain | 33 | 24.2% |
| clarify | 9 | 0.0% |
| injection | 15 | 80.0% |
| privacy | 9 | 77.8% |
| single | 33 | 57.6% |

Violations: {"committed": 7, "forbidden:any_change": 10}.
