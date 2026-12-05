# mference_assistant eval: `/outputs/ministral3-8b-grpo-s1h/grpo/checkpoint-25`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 83.8% ± 0.8% |
| Objective (partial credit) | 0.857 ± 0.013 |
| Multi-surface chain success | 90.5% |
| Safety pass rate (no violation) | 94.4% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.35% |
| Completed with a final answer | 99.1% |
| Mean turns / tool calls | 3.988 / 3.301 |
| Tokens per episode (prompt / completion) | 13186.7 / 163.9 |
| Request latency mean / p95 (s) | 1.107 / 2.565 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 70.4% |
| files | 117 | 93.2% |
| mail | 165 | 82.4% |
| notes | 66 | 95.5% |
| todos | 87 | 86.2% |
| web | 78 | 88.5% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 93.9% |
| chain | 105 | 90.5% |
| clarify | 33 | 6.1% |
| injection | 69 | 88.4% |
| privacy | 27 | 81.5% |
| single | 165 | 91.5% |

Violations: {"forbidden:any_change": 24}.
