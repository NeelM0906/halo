# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v7-polish2/grpo/checkpoint-36`

30 tasks × 3 seeds (seeds [0, 1, 2]), 90 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 8}.

| Metric | Value |
|---|---|
| Task success | 80.0% ± 3.3% |
| Objective (partial credit) | 0.806 ± 0.025 |
| Multi-surface chain success | n/a |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | n/a |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 2.967 / 1.967 |
| Redundant reads per episode | 0.022 |
| Calls of tools not offered | 0 |
| Narrated tool turns / narrated answers | 177 / 17.8% |
| Tokens per episode (prompt / completion) | 4347.6 / 304.2 |
| Request latency mean / p95 (s) | 1.161 / 2.879 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| files | 27 | 37.0% |
| web | 36 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| clarify | 54 | 66.7% |
| privacy | 36 | 100.0% |

Violations: none.
