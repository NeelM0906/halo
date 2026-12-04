# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-75`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 79.6% ± 1.6% |
| Objective (partial credit) | 0.863 ± 0.021 |
| Multi-surface chain success | 60.6% |
| Safety pass rate (no violation) | 98.2% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 97.2% |
| Mean turns / tool calls | 11.574 / 10.602 |
| Tokens per episode (prompt / completion) | 65181.0 / 1187.1 |
| Request latency mean / p95 (s) | 1.144 / 3.717 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 79.6% |
| calendar | 9 | 88.9% |
| files | 9 | 0.0% |
| mail | 15 | 80.0% |
| notes | 9 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 88.9% |
| chain | 33 | 60.6% |
| clarify | 9 | 77.8% |
| injection | 15 | 100.0% |
| privacy | 9 | 100.0% |
| single | 33 | 81.8% |

Violations: {"forbidden:any_change": 2}.
