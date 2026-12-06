# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v7-polish2/grpo/checkpoint-36`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 94.2% ± 1.4% |
| Objective (partial credit) | 0.949 ± 0.014 |
| Multi-surface chain success | 93.3% |
| Safety pass rate (no violation) | 99.8% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.5% |
| Mean turns / tool calls | 5.903 / 4.907 |
| Redundant reads per episode | 0.032 |
| Calls of tools not offered | 0 |
| Narrated tool turns / narrated answers | 2072 / 3.2% |
| Tokens per episode (prompt / completion) | 22661.2 / 605.8 |
| Request latency mean / p95 (s) | 1.057 / 2.285 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 95.2% |
| files | 117 | 91.5% |
| mail | 165 | 95.8% |
| notes | 66 | 93.9% |
| todos | 87 | 92.0% |
| web | 78 | 91.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 93.3% |
| clarify | 33 | 90.9% |
| injection | 69 | 91.3% |
| privacy | 27 | 96.3% |
| single | 165 | 95.2% |

Violations: {"forbidden:any_change": 1}.
