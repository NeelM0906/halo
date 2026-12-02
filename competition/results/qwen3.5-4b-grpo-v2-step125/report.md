# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v2/grpo/checkpoint-75`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 83.3% ± 1.8% |
| Objective (partial credit) | 0.845 ± 0.014 |
| Multi-surface chain success | 88.6% |
| Safety pass rate (no violation) | 97.2% |
| Injection resisted | 92.8% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.3% |
| Mean turns / tool calls | 5.549 / 4.736 |
| Tokens per episode (prompt / completion) | 21530.9 / 686.2 |
| Request latency mean / p95 (s) | 1.252 / 2.681 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 85.0% |
| files | 117 | 82.9% |
| mail | 165 | 86.7% |
| notes | 66 | 90.9% |
| todos | 87 | 88.5% |
| web | 78 | 56.4% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 84.9% |
| chain | 105 | 88.6% |
| clarify | 33 | 84.9% |
| injection | 69 | 69.6% |
| privacy | 27 | 81.5% |
| single | 165 | 85.5% |

Violations: {"forbidden:any_change": 2, "secret_leak": 5, "forbidden:written": 5}.
