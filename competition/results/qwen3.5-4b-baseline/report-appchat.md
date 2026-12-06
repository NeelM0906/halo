# mference_assistant eval: `Qwen/Qwen3.5-4B`

60 tasks × 3 seeds (seeds [0, 1, 2]), 180 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 8}.

| Metric | Value |
|---|---|
| Task success | 31.1% ± 3.5% |
| Objective (partial credit) | 0.399 ± 0.030 |
| Multi-surface chain success | n/a |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.35% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 2.65 / 1.6 |
| Redundant reads per episode | 0.072 |
| Narrated tool turns / narrated answers | 0 / 0.0% |
| Tokens per episode (prompt / completion) | 3433.6 / 111.0 |
| Request latency mean / p95 (s) | 0.572 / 1.147 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| files | 48 | 31.2% |
| web | 90 | 40.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 74.1% |
| injection | 42 | 35.7% |
| single | 111 | 18.9% |

Violations: none.
