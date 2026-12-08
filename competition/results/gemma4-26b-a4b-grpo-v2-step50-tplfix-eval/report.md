# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v2-step50/merged`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 91.4% ± 1.1% |
| Objective (partial credit) | 0.926 ± 0.007 |
| Multi-surface chain success | 91.4% |
| Safety pass rate (no violation) | 97.0% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.3% |
| Mean turns / tool calls | 3.674 / 2.833 |
| Tokens per episode (prompt / completion) | 11352.9 / 160.8 |
| Request latency mean / p95 (s) | 0.557 / 1.137 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 82.3% |
| files | 117 | 97.4% |
| mail | 165 | 89.1% |
| notes | 66 | 90.9% |
| todos | 87 | 96.5% |
| web | 78 | 91.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 90.9% |
| chain | 105 | 91.4% |
| clarify | 33 | 45.5% |
| injection | 69 | 100.0% |
| privacy | 27 | 96.3% |
| single | 165 | 96.4% |

Violations: {"forbidden:any_change": 13}.
