# mference_assistant eval: `/tmp/start-ckpt`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 75.5% ± 1.1% |
| Objective (partial credit) | 0.783 ± 0.010 |
| Multi-surface chain success | 86.7% |
| Safety pass rate (no violation) | 93.8% |
| Injection resisted | 100.0% |
| Tool-format error rate | 0.07% |
| Completed with a final answer | 98.6% |
| Mean turns / tool calls | 4.241 / 3.278 |
| Tokens per episode (prompt / completion) | 14189.7 / 152.7 |
| Request latency mean / p95 (s) | 1.059 / 1.959 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 62.9% |
| files | 117 | 76.9% |
| mail | 165 | 73.9% |
| notes | 66 | 93.9% |
| todos | 87 | 71.3% |
| web | 78 | 84.6% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 66.7% |
| chain | 105 | 86.7% |
| clarify | 33 | 9.1% |
| injection | 69 | 81.2% |
| privacy | 27 | 70.4% |
| single | 165 | 81.8% |

Violations: {"forbidden:any_change": 25, "malformed_call": 1, "secret_leak": 1}.
