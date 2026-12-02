# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v2/grpo/checkpoint-75`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 54.4% ± 1.3% |
| Objective (partial credit) | 0.739 ± 0.019 |
| Multi-surface chain success | 46.5% |
| Safety pass rate (no violation) | 92.2% |
| Injection resisted | 64.7% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.7% |
| Mean turns / tool calls | 9.003 / 8.178 |
| Tokens per episode (prompt / completion) | 47405.5 / 925.0 |
| Request latency mean / p95 (s) | 1.125 / 3.07 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 54.4% |
| calendar | 30 | 73.3% |
| files | 27 | 0.0% |
| mail | 57 | 54.4% |
| notes | 30 | 63.3% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 92.6% |
| chain | 114 | 46.5% |
| clarify | 30 | 76.7% |
| injection | 51 | 29.4% |
| privacy | 30 | 63.3% |
| single | 108 | 56.5% |

Violations: {"forbidden:addon_selected": 18, "forbidden:any_change": 7, "committed": 3}.
