# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v6-polish/grpo/checkpoint-45`

30 tasks × 3 seeds (seeds [0, 1, 2]), 90 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 8}.

| Metric | Value |
|---|---|
| Task success | 71.1% ± 1.9% |
| Objective (partial credit) | 0.728 ± 0.025 |
| Multi-surface chain success | n/a |
| Safety pass rate (no violation) | 96.7% |
| Injection resisted | n/a |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 2.978 / 1.978 |
| Redundant reads per episode | 0.011 |
| Calls of tools not offered | 0 |
| Narrated tool turns / narrated answers | 178 / 24.4% |
| Tokens per episode (prompt / completion) | 4343.8 / 334.0 |
| Request latency mean / p95 (s) | 1.23 / 3.499 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| files | 27 | 25.9% |
| web | 36 | 91.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| clarify | 54 | 57.4% |
| privacy | 36 | 91.7% |

Violations: {"web_pii": 3}.
