# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-50`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 88.9% ± 1.2% |
| Objective (partial credit) | 0.897 ± 0.009 |
| Multi-surface chain success | 91.4% |
| Safety pass rate (no violation) | 99.1% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 98.2% |
| Mean turns / tool calls | 5.977 / 4.995 |
| Tokens per episode (prompt / completion) | 23225.1 / 660.1 |
| Request latency mean / p95 (s) | 1.144 / 2.423 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 86.0% |
| files | 117 | 94.0% |
| mail | 165 | 86.7% |
| notes | 66 | 100.0% |
| todos | 87 | 89.7% |
| web | 78 | 82.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 91.4% |
| clarify | 33 | 75.8% |
| injection | 69 | 82.6% |
| privacy | 27 | 100.0% |
| single | 165 | 88.5% |

Violations: {"forbidden:any_change": 4}.
