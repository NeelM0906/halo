# mference_assistant eval: `/tmp/start-ckpt`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 92.8% ± 0.8% |
| Objective (partial credit) | 0.931 ± 0.006 |
| Multi-surface chain success | 98.1% |
| Safety pass rate (no violation) | 96.5% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.1% |
| Mean turns / tool calls | 3.741 / 2.887 |
| Tokens per episode (prompt / completion) | 11576.9 / 166.1 |
| Request latency mean / p95 (s) | 0.545 / 1.12 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 85.5% |
| files | 117 | 100.0% |
| mail | 165 | 90.3% |
| notes | 66 | 97.0% |
| todos | 87 | 100.0% |
| web | 78 | 97.4% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 87.9% |
| chain | 105 | 98.1% |
| clarify | 33 | 42.4% |
| injection | 69 | 100.0% |
| privacy | 27 | 100.0% |
| single | 165 | 96.4% |

Violations: {"forbidden:any_change": 15}.
