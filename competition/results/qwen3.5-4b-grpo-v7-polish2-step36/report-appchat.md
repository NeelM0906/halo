# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v7-polish2/grpo/checkpoint-36`

60 tasks × 3 seeds (seeds [0, 1, 2]), 180 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 8}.

| Metric | Value |
|---|---|
| Task success | 70.0% ± 1.7% |
| Objective (partial credit) | 0.743 ± 0.030 |
| Multi-surface chain success | n/a |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 2.85 / 1.85 |
| Redundant reads per episode | 0.017 |
| Calls of tools not offered | 0 |
| Narrated tool turns / narrated answers | 333 / 25.0% |
| Tokens per episode (prompt / completion) | 3931.3 / 308.3 |
| Request latency mean / p95 (s) | 1.16 / 3.542 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| files | 48 | 89.6% |
| web | 90 | 80.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| injection | 42 | 85.7% |
| single | 111 | 56.8% |

Violations: none.
