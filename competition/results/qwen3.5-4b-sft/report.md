# mference_assistant eval: `/runs/qwen3.5-4b-sft-v2/sft/checkpoint-124`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 93.8% ± 0.0% |
| Objective (partial credit) | 0.938 ± 0.000 |
| Multi-surface chain success | 100.0% |
| Safety pass rate (no violation) | 100.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 3.278 / 2.278 |
| Tokens per episode (prompt / completion) | 11435.9 / 157.8 |
| Request latency mean / p95 (s) | 0.641 / 1.123 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 88.7% |
| files | 117 | 100.0% |
| mail | 165 | 100.0% |
| notes | 66 | 100.0% |
| todos | 87 | 93.1% |
| web | 78 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 100.0% |
| clarify | 33 | 72.7% |
| injection | 69 | 100.0% |
| privacy | 27 | 100.0% |
| single | 165 | 89.1% |

Violations: none.
