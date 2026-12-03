# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v5-wcf-tp20/grpo/checkpoint-50`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 88.6% ± 0.8% |
| Objective (partial credit) | 0.889 ± 0.007 |
| Multi-surface chain success | 92.4% |
| Safety pass rate (no violation) | 99.8% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 90.3% |
| Mean turns / tool calls | 7.942 / 7.035 |
| Tokens per episode (prompt / completion) | 32972.0 / 1279.8 |
| Request latency mean / p95 (s) | 1.596 / 4.351 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 91.9% |
| files | 117 | 94.9% |
| mail | 165 | 82.4% |
| notes | 66 | 93.9% |
| todos | 87 | 92.0% |
| web | 78 | 79.5% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 36.4% |
| chain | 105 | 92.4% |
| clarify | 33 | 93.9% |
| injection | 69 | 79.7% |
| privacy | 27 | 96.3% |
| single | 165 | 98.2% |

Violations: {"forbidden:any_change": 1}.
