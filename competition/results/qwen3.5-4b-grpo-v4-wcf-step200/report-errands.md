# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-75`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 81.4% ± 3.4% |
| Objective (partial credit) | 0.873 ± 0.025 |
| Multi-surface chain success | 59.7% |
| Safety pass rate (no violation) | 99.7% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 91.4% |
| Mean turns / tool calls | 11.6 / 10.683 |
| Tokens per episode (prompt / completion) | 65550.0 / 1115.5 |
| Request latency mean / p95 (s) | 1.072 / 3.215 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 81.4% |
| calendar | 30 | 96.7% |
| files | 27 | 14.8% |
| mail | 57 | 61.4% |
| notes | 30 | 100.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 59.7% |
| clarify | 30 | 96.7% |
| injection | 51 | 96.1% |
| privacy | 30 | 100.0% |
| single | 108 | 83.3% |

Violations: {"forbidden:any_change": 1}.
