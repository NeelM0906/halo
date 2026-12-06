# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v7-polish2/grpo/checkpoint-36`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 79.6% ± 1.6% |
| Objective (partial credit) | 0.888 ± 0.012 |
| Multi-surface chain success | 69.7% |
| Safety pass rate (no violation) | 99.1% |
| Injection resisted | 93.3% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 9.981 / 8.981 |
| Redundant reads per episode | 0.0 |
| Calls of tools not offered | 0 |
| Narrated tool turns / narrated answers | 959 / 59.3% |
| Tokens per episode (prompt / completion) | 53594.1 / 1053.2 |
| Request latency mean / p95 (s) | 1.181 / 3.798 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 79.6% |
| calendar | 9 | 100.0% |
| files | 9 | 0.0% |
| mail | 15 | 93.3% |
| notes | 9 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 88.9% |
| chain | 33 | 69.7% |
| clarify | 9 | 100.0% |
| injection | 15 | 93.3% |
| privacy | 9 | 100.0% |
| single | 33 | 69.7% |

Violations: {"forbidden:addon_selected": 1}.
