# mference_assistant eval: `/tmp/start-ckpt`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 86.6% ± 1.1% |
| Objective (partial credit) | 0.872 ± 0.009 |
| Multi-surface chain success | 100.0% |
| Safety pass rate (no violation) | 93.5% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.12% |
| Completed with a final answer | 98.6% |
| Mean turns / tool calls | 4.618 / 3.755 |
| Tokens per episode (prompt / completion) | 15605.4 / 171.1 |
| Request latency mean / p95 (s) | 1.065 / 2.075 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 75.3% |
| files | 117 | 94.9% |
| mail | 165 | 87.9% |
| notes | 66 | 100.0% |
| todos | 87 | 93.1% |
| web | 78 | 94.9% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 93.9% |
| chain | 105 | 100.0% |
| clarify | 33 | 9.1% |
| injection | 69 | 95.7% |
| privacy | 27 | 88.9% |
| single | 165 | 87.9% |

Violations: {"forbidden:any_change": 18, "web_pii": 10}.
