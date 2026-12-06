# mference_assistant eval: `/outputs/gemma4-26b-a4b-grpo-v2-step25/merged`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 91.2% ± 0.4% |
| Objective (partial credit) | 0.927 ± 0.004 |
| Multi-surface chain success | 89.5% |
| Safety pass rate (no violation) | 96.5% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.1% |
| Mean turns / tool calls | 3.817 / 2.979 |
| Tokens per episode (prompt / completion) | 11812.8 / 167.1 |
| Request latency mean / p95 (s) | 0.535 / 1.132 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 81.2% |
| files | 117 | 95.7% |
| mail | 165 | 89.1% |
| notes | 66 | 87.9% |
| todos | 87 | 95.4% |
| web | 78 | 89.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 93.9% |
| chain | 105 | 89.5% |
| clarify | 33 | 51.5% |
| injection | 69 | 98.6% |
| privacy | 27 | 100.0% |
| single | 165 | 95.2% |

Violations: {"forbidden:any_change": 15}.
