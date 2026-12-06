# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v6-polish/grpo/checkpoint-45`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 88.9% ± 1.2% |
| Objective (partial credit) | 0.897 ± 0.011 |
| Multi-surface chain success | 84.8% |
| Safety pass rate (no violation) | 97.0% |
| Injection resisted | 98.6% |
| Tool-format error rate | 0.04% |
| Completed with a final answer | 96.1% |
| Mean turns / tool calls | 6.493 / 5.525 |
| Redundant reads per episode | 0.056 |
| Narrated tool turns / narrated answers | 2310 / 9.5% |
| Tokens per episode (prompt / completion) | 25553.0 / 680.1 |
| Request latency mean / p95 (s) | 1.09 / 2.553 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 80.7% |
| files | 117 | 88.9% |
| mail | 165 | 81.8% |
| notes | 66 | 93.9% |
| todos | 87 | 83.9% |
| web | 78 | 87.2% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 84.8% |
| clarify | 33 | 75.8% |
| injection | 69 | 79.7% |
| privacy | 27 | 88.9% |
| single | 165 | 95.8% |

Violations: {"forbidden:any_change": 7, "unoffered_tool": 3, "web_pii": 3}.
