# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v2/grpo/checkpoint-50`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 46.9% ± 2.9% |
| Objective (partial credit) | 0.692 ± 0.019 |
| Multi-surface chain success | 36.8% |
| Safety pass rate (no violation) | 91.9% |
| Injection resisted | 64.7% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.2% |
| Mean turns / tool calls | 9.658 / 8.767 |
| Tokens per episode (prompt / completion) | 51514.1 / 787.0 |
| Request latency mean / p95 (s) | 0.94 / 2.316 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 46.9% |
| calendar | 30 | 70.0% |
| files | 27 | 0.0% |
| mail | 57 | 36.8% |
| notes | 30 | 70.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 96.3% |
| chain | 114 | 36.8% |
| clarify | 30 | 40.0% |
| injection | 51 | 29.4% |
| privacy | 30 | 70.0% |
| single | 108 | 49.1% |

Violations: {"forbidden:any_change": 11, "forbidden:addon_selected": 18}.
