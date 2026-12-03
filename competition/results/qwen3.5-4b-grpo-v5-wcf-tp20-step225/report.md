# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v5-wcf-tp20/grpo/checkpoint-25`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 91.7% ± 1.2% |
| Objective (partial credit) | 0.934 ± 0.007 |
| Multi-surface chain success | 91.4% |
| Safety pass rate (no violation) | 98.6% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 6.104 / 5.104 |
| Tokens per episode (prompt / completion) | 23826.2 / 694.3 |
| Request latency mean / p95 (s) | 1.174 / 2.489 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 86.6% |
| files | 117 | 85.5% |
| mail | 165 | 88.5% |
| notes | 66 | 98.5% |
| todos | 87 | 87.4% |
| web | 78 | 96.2% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 91.4% |
| clarify | 33 | 75.8% |
| injection | 69 | 79.7% |
| privacy | 27 | 100.0% |
| single | 165 | 97.0% |

Violations: {"forbidden:any_change": 6}.
