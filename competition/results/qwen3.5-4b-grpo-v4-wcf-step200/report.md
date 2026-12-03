# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-75`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 87.7% ± 4.5% |
| Objective (partial credit) | 0.886 ± 0.041 |
| Multi-surface chain success | 79.0% |
| Safety pass rate (no violation) | 99.3% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.04% |
| Completed with a final answer | 94.0% |
| Mean turns / tool calls | 7.463 / 6.521 |
| Tokens per episode (prompt / completion) | 29838.0 / 772.2 |
| Request latency mean / p95 (s) | 1.079 / 2.363 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 82.8% |
| files | 117 | 87.2% |
| mail | 165 | 87.3% |
| notes | 66 | 84.9% |
| todos | 87 | 81.6% |
| web | 78 | 76.9% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 79.0% |
| clarify | 33 | 87.9% |
| injection | 69 | 79.7% |
| privacy | 27 | 100.0% |
| single | 165 | 92.1% |

Violations: {"forbidden:any_change": 2, "unoffered_tool": 1}.
