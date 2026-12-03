# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v3/grpo/checkpoint-25`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 82.9% ± 2.4% |
| Objective (partial credit) | 0.847 ± 0.024 |
| Multi-surface chain success | 84.8% |
| Safety pass rate (no violation) | 99.1% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 4.9 / 4.042 |
| Tokens per episode (prompt / completion) | 18688.7 / 776.0 |
| Request latency mean / p95 (s) | 1.553 / 3.656 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 81.2% |
| files | 117 | 87.2% |
| mail | 165 | 89.1% |
| notes | 66 | 86.4% |
| todos | 87 | 94.2% |
| web | 78 | 56.4% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 81.8% |
| chain | 105 | 84.8% |
| clarify | 33 | 84.9% |
| injection | 69 | 72.5% |
| privacy | 27 | 92.6% |
| single | 165 | 84.2% |

Violations: {"forbidden:any_change": 4}.
