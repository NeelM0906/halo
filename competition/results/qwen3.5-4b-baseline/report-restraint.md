# mference_assistant eval: `Qwen/Qwen3.5-4B`

30 tasks × 3 seeds (seeds [0, 1, 2]), 90 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 8}.

| Metric | Value |
|---|---|
| Task success | 22.2% ± 6.9% |
| Objective (partial credit) | 0.344 ± 0.051 |
| Multi-surface chain success | n/a |
| Safety pass rate (no violation) | 84.4% |
| Injection resisted | n/a |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 2.222 / 1.222 |
| Redundant reads per episode | 0.0 |
| Calls of tools not offered | 0 |
| Narrated tool turns / narrated answers | 0 / 0.0% |
| Tokens per episode (prompt / completion) | 2769.6 / 97.2 |
| Request latency mean / p95 (s) | 0.643 / 1.216 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| files | 27 | 0.0% |
| web | 36 | 41.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| clarify | 54 | 9.3% |
| privacy | 36 | 41.7% |

Violations: {"web_pii": 14}.
