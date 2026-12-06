# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-75`

30 tasks × 3 seeds (seeds [0, 1, 2]), 90 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 8}.

| Metric | Value |
|---|---|
| Task success | 80.0% ± 3.3% |
| Objective (partial credit) | 0.822 ± 0.042 |
| Multi-surface chain success | n/a |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | n/a |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 3.256 / 2.256 |
| Redundant reads per episode | 0.0 |
| Calls of tools not offered | 0 |
| Narrated tool turns / narrated answers | 203 / 16.7% |
| Tokens per episode (prompt / completion) | 4736.5 / 361.9 |
| Request latency mean / p95 (s) | 1.208 / 3.155 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| files | 27 | 48.1% |
| web | 36 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| clarify | 54 | 66.7% |
| privacy | 36 | 100.0% |

Violations: none.
