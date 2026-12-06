# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v6-polish/grpo/checkpoint-45`

60 tasks × 3 seeds (seeds [0, 1, 2]), 180 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 8}.

| Metric | Value |
|---|---|
| Task success | 68.3% ± 1.7% |
| Objective (partial credit) | 0.769 ± 0.017 |
| Multi-surface chain success | n/a |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 3.017 / 2.017 |
| Redundant reads per episode | 0.022 |
| Narrated tool turns / narrated answers | 363 / 21.7% |
| Tokens per episode (prompt / completion) | 4317.4 / 348.1 |
| Request latency mean / p95 (s) | 1.214 / 3.485 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| files | 48 | 91.7% |
| web | 90 | 80.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| injection | 42 | 97.6% |
| single | 111 | 49.5% |

Violations: none.
