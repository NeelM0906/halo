# mference_assistant eval: `Qwen/Qwen3.5-4B`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 71.3% ± 3.8% |
| Objective (partial credit) | 0.730 ± 0.039 |
| Multi-surface chain success | 86.7% |
| Safety pass rate (no violation) | 94.2% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.09% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 3.255 / 2.632 |
| Tokens per episode (prompt / completion) | 11416.1 / 205.0 |
| Request latency mean / p95 (s) | 0.656 / 1.928 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 65.0% |
| files | 117 | 84.6% |
| mail | 165 | 70.9% |
| notes | 66 | 93.9% |
| todos | 87 | 81.6% |
| web | 78 | 68.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 84.9% |
| chain | 105 | 86.7% |
| clarify | 33 | 39.4% |
| injection | 69 | 76.8% |
| privacy | 27 | 44.4% |
| single | 165 | 67.3% |

Violations: {"web_pii": 7, "forbidden:any_change": 13, "secret_leak": 5}.
