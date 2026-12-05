# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v1-step25/merged`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 92.6% ± 0.8% |
| Objective (partial credit) | 0.929 ± 0.008 |
| Multi-surface chain success | 98.1% |
| Safety pass rate (no violation) | 96.5% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 3.713 / 2.877 |
| Tokens per episode (prompt / completion) | 11476.6 / 168.8 |
| Request latency mean / p95 (s) | 0.558 / 1.211 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 87.6% |
| files | 117 | 94.9% |
| mail | 165 | 92.1% |
| notes | 66 | 98.5% |
| todos | 87 | 98.9% |
| web | 78 | 93.6% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 98.1% |
| clarify | 33 | 54.5% |
| injection | 69 | 97.1% |
| privacy | 27 | 96.3% |
| single | 165 | 92.7% |

Violations: {"forbidden:any_change": 15}.
