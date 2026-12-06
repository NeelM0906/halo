# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v2-step50/merged`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 92.8% ± 1.4% |
| Objective (partial credit) | 0.939 ± 0.009 |
| Multi-surface chain success | 93.3% |
| Safety pass rate (no violation) | 96.5% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.3% |
| Mean turns / tool calls | 3.792 / 2.949 |
| Tokens per episode (prompt / completion) | 11744.9 / 170.2 |
| Request latency mean / p95 (s) | 0.537 / 1.138 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 83.3% |
| files | 117 | 97.4% |
| mail | 165 | 90.9% |
| notes | 66 | 92.4% |
| todos | 87 | 96.5% |
| web | 78 | 93.6% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 93.3% |
| clarify | 33 | 54.5% |
| injection | 69 | 98.6% |
| privacy | 27 | 100.0% |
| single | 165 | 95.2% |

Violations: {"forbidden:any_change": 15}.
