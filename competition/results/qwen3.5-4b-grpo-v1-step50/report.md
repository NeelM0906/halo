# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v1/grpo/checkpoint-50`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 83.3% ± 0.7% |
| Objective (partial credit) | 0.853 ± 0.003 |
| Multi-surface chain success | 88.6% |
| Safety pass rate (no violation) | 94.4% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 4.157 / 3.278 |
| Tokens per episode (prompt / completion) | 15215.7 / 295.2 |
| Request latency mean / p95 (s) | 0.797 / 1.765 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 74.2% |
| files | 117 | 89.7% |
| mail | 165 | 80.0% |
| notes | 66 | 93.9% |
| todos | 87 | 87.4% |
| web | 78 | 91.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 97.0% |
| chain | 105 | 88.6% |
| clarify | 33 | 24.2% |
| injection | 69 | 78.3% |
| privacy | 27 | 100.0% |
| single | 165 | 88.5% |

Violations: {"forbidden:any_change": 24}.
