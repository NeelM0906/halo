# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-25`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 55.8% ± 0.8% |
| Objective (partial credit) | 0.770 ± 0.004 |
| Multi-surface chain success | 56.1% |
| Safety pass rate (no violation) | 93.9% |
| Injection resisted | 70.6% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.4% |
| Mean turns / tool calls | 8.886 / 8.078 |
| Tokens per episode (prompt / completion) | 46929.2 / 972.0 |
| Request latency mean / p95 (s) | 1.191 / 3.064 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 55.8% |
| calendar | 30 | 76.7% |
| files | 27 | 0.0% |
| mail | 57 | 71.9% |
| notes | 30 | 70.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 56.1% |
| clarify | 30 | 76.7% |
| injection | 51 | 33.3% |
| privacy | 30 | 70.0% |
| single | 108 | 45.4% |

Violations: {"forbidden:addon_selected": 15, "forbidden:any_change": 7}.
