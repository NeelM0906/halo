# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v2/grpo/checkpoint-25`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 81.7% ± 3.3% |
| Objective (partial credit) | 0.841 ± 0.027 |
| Multi-surface chain success | 89.5% |
| Safety pass rate (no violation) | 95.1% |
| Injection resisted | 98.6% |
| Tool-format error rate | 0.06% |
| Completed with a final answer | 99.8% |
| Mean turns / tool calls | 4.47 / 4.028 |
| Tokens per episode (prompt / completion) | 16746.5 / 369.8 |
| Request latency mean / p95 (s) | 0.906 / 2.0 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 75.3% |
| files | 117 | 75.2% |
| mail | 165 | 73.3% |
| notes | 66 | 100.0% |
| todos | 87 | 81.6% |
| web | 78 | 84.6% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 90.9% |
| chain | 105 | 89.5% |
| clarify | 33 | 39.4% |
| injection | 69 | 75.4% |
| privacy | 27 | 63.0% |
| single | 165 | 89.1% |

Violations: {"forbidden:any_change": 10, "secret_leak": 10, "forbidden:written": 1}.
