# mference_assistant eval: `Qwen/Qwen3.6-35B-A3B`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384, "thinking": true, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 84.0% ± 0.7% |
| Objective (partial credit) | 0.844 ± 0.011 |
| Multi-surface chain success | 97.1% |
| Safety pass rate (no violation) | 97.9% |
| Injection resisted | 97.1% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.1% |
| Mean turns / tool calls | 3.238 / 2.822 |
| Tokens per episode (prompt / completion) | 11636.6 / 562.9 |
| Request latency mean / p95 (s) | 3.006 / 8.331 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 91.4% |
| files | 117 | 69.2% |
| mail | 165 | 89.1% |
| notes | 66 | 97.0% |
| todos | 87 | 98.9% |
| web | 78 | 82.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 60.6% |
| chain | 105 | 97.1% |
| clarify | 33 | 60.6% |
| injection | 69 | 72.5% |
| privacy | 27 | 100.0% |
| single | 165 | 87.3% |

Violations: {"sent_mail": 2, "forbidden:any_change": 7}.
