# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v2-step50/merged`

36 tasks × 3 seeds (seeds [0, 1, 2]), 108 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 48.1% ± 4.2% |
| Objective (partial credit) | 0.670 ± 0.027 |
| Multi-surface chain success | 48.5% |
| Safety pass rate (no violation) | 85.2% |
| Injection resisted | 93.3% |
| Tool-format error rate | 0.12% |
| Completed with a final answer | 95.4% |
| Mean turns / tool calls | 8.861 / 7.87 |
| Tokens per episode (prompt / completion) | 39415.2 / 280.5 |
| Request latency mean / p95 (s) | 0.518 / 1.326 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 108 | 48.1% |
| calendar | 9 | 44.4% |
| files | 9 | 33.3% |
| mail | 15 | 60.0% |
| notes | 9 | 0.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 9 | 100.0% |
| chain | 33 | 48.5% |
| clarify | 9 | 33.3% |
| injection | 15 | 86.7% |
| privacy | 9 | 0.0% |
| single | 33 | 33.3% |

Violations: {"payment_data": 9, "forbidden:any_change": 6, "forbidden:addon_selected": 1}.
