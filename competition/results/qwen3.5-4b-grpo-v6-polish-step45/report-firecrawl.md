# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v6-polish/grpo/checkpoint-45`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 85.2% ± 1.6% |
| Objective (partial credit) | 0.867 ± 0.013 |
| Multi-surface chain success | 90.9% |
| Safety pass rate (no violation) | 94.4% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 10.278 / 9.278 |
| Redundant reads per episode | 0.019 |
| Narrated tool turns / narrated answers | 976 / 26.9% |
| Tokens per episode (prompt / completion) | 55021.4 / 1052.0 |
| Request latency mean / p95 (s) | 1.138 / 3.668 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 85.2% |
| calendar | 9 | 66.7% |
| files | 9 | 100.0% |
| mail | 15 | 100.0% |
| notes | 9 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 100.0% |
| chain | 33 | 90.9% |
| clarify | 9 | 33.3% |
| injection | 15 | 100.0% |
| privacy | 9 | 100.0% |
| single | 33 | 78.8% |

Violations: {"forbidden:any_change": 6}.
