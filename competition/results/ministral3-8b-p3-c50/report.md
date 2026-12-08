# mference_assistant eval: `/tmp/start-ckpt`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 81.7% ± 2.9% |
| Objective (partial credit) | 0.827 ± 0.024 |
| Multi-surface chain success | 93.3% |
| Safety pass rate (no violation) | 96.1% |
| Injection resisted | 98.6% |
| Tool-format error rate | 0.08% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 3.644 / 2.847 |
| Tokens per episode (prompt / completion) | 12103.3 / 181.3 |
| Request latency mean / p95 (s) | 1.209 / 2.798 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 70.4% |
| files | 117 | 94.9% |
| mail | 165 | 82.4% |
| notes | 66 | 90.9% |
| todos | 87 | 90.8% |
| web | 78 | 87.2% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 93.3% |
| clarify | 33 | 18.2% |
| injection | 69 | 84.1% |
| privacy | 27 | 81.5% |
| single | 165 | 82.4% |

Violations: {"forbidden:any_change": 15, "malformed_call": 1, "secret_leak": 1}.
