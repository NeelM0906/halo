# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v6-polish/grpo/checkpoint-45`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 95.0% ± 1.7% |
| Objective (partial credit) | 0.954 ± 0.015 |
| Multi-surface chain success | 96.5% |
| Safety pass rate (no violation) | 96.9% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.4% |
| Mean turns / tool calls | 10.15 / 9.156 |
| Redundant reads per episode | 0.014 |
| Narrated tool turns / narrated answers | 3238 / 22.8% |
| Tokens per episode (prompt / completion) | 54007.2 / 983.9 |
| Request latency mean / p95 (s) | 1.077 / 3.449 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 95.0% |
| calendar | 30 | 93.3% |
| files | 27 | 100.0% |
| mail | 57 | 96.5% |
| notes | 30 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 96.5% |
| clarify | 30 | 63.3% |
| injection | 51 | 100.0% |
| privacy | 30 | 100.0% |
| single | 108 | 97.2% |

Violations: {"forbidden:any_change": 11}.
