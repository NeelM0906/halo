# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-75`

60 tasks × 3 seeds (seeds [0, 1, 2]), 180 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 8}.

| Metric | Value |
|---|---|
| Task success | 58.9% ± 2.5% |
| Objective (partial credit) | 0.659 ± 0.011 |
| Multi-surface chain success | n/a |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 3.589 / 2.589 |
| Redundant reads per episode | 0.039 |
| Narrated tool turns / narrated answers | 466 / 24.4% |
| Tokens per episode (prompt / completion) | 5265.2 / 414.3 |
| Request latency mean / p95 (s) | 1.218 / 3.399 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| files | 48 | 89.6% |
| web | 90 | 65.6% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| injection | 42 | 69.0% |
| single | 111 | 45.1% |

Violations: none.
