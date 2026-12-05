# mference_assistant eval: `mistralai/Ministral-3-8B-Instruct-2512-BF16`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 48.4% ± 3.1% |
| Objective (partial credit) | 0.488 ± 0.030 |
| Multi-surface chain success | 43.8% |
| Safety pass rate (no violation) | 98.6% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 2.44 / 1.597 |
| Tokens per episode (prompt / completion) | 7867.2 / 102.4 |
| Request latency mean / p95 (s) | 1.147 / 2.51 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 43.5% |
| files | 117 | 34.2% |
| mail | 165 | 50.3% |
| notes | 66 | 45.5% |
| todos | 87 | 25.3% |
| web | 78 | 51.3% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 84.9% |
| chain | 105 | 43.8% |
| clarify | 33 | 15.2% |
| injection | 69 | 44.9% |
| privacy | 27 | 55.6% |
| single | 165 | 50.9% |

Violations: {"forbidden:any_change": 5, "web_pii": 1}.
