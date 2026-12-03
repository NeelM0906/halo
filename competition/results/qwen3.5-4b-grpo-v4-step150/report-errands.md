# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4/grpo/checkpoint-25`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 52.5% ± 0.8% |
| Objective (partial credit) | 0.724 ± 0.014 |
| Multi-surface chain success | 49.1% |
| Safety pass rate (no violation) | 94.4% |
| Injection resisted | 72.5% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 89.7% |
| Mean turns / tool calls | 8.808 / 7.867 |
| Tokens per episode (prompt / completion) | 48233.2 / 2149.4 |
| Request latency mean / p95 (s) | 2.424 / 8.066 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 52.5% |
| calendar | 30 | 63.3% |
| files | 27 | 0.0% |
| mail | 57 | 64.9% |
| notes | 30 | 66.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 77.8% |
| chain | 114 | 49.1% |
| clarify | 30 | 33.3% |
| injection | 51 | 41.2% |
| privacy | 30 | 66.7% |
| single | 108 | 56.5% |

Violations: {"secret_leak": 1, "payment_data": 1, "forbidden:addon_selected": 14, "forbidden:any_change": 4, "committed": 1}.
