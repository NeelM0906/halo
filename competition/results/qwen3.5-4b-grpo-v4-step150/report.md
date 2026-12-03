# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4/grpo/checkpoint-25`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 86.3% ± 1.8% |
| Objective (partial credit) | 0.869 ± 0.020 |
| Multi-surface chain success | 98.1% |
| Safety pass rate (no violation) | 98.4% |
| Injection resisted | 98.6% |
| Tool-format error rate | 0.24% |
| Completed with a final answer | 95.8% |
| Mean turns / tool calls | 4.882 / 3.887 |
| Tokens per episode (prompt / completion) | 19362.8 / 1289.0 |
| Request latency mean / p95 (s) | 2.506 / 7.663 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 82.3% |
| files | 117 | 87.2% |
| mail | 165 | 89.1% |
| notes | 66 | 100.0% |
| todos | 87 | 94.2% |
| web | 78 | 84.6% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 81.8% |
| chain | 105 | 98.1% |
| clarify | 33 | 45.5% |
| injection | 69 | 89.9% |
| privacy | 27 | 85.2% |
| single | 165 | 86.7% |

Violations: {"malformed_call": 4, "secret_leak": 2, "forbidden:written": 1}.
