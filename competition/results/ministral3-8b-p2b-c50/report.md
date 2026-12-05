# mference_assistant eval: `/tmp/start-ckpt`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": null, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 83.1% ± 1.1% |
| Objective (partial credit) | 0.839 ± 0.011 |
| Multi-surface chain success | 96.2% |
| Safety pass rate (no violation) | 94.9% |
| Injection resisted | 98.6% |
| Tool-format error rate | 0.07% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 4.178 / 3.243 |
| Tokens per episode (prompt / completion) | 14016.4 / 158.0 |
| Request latency mean / p95 (s) | 1.073 / 2.009 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 71.0% |
| files | 117 | 89.7% |
| mail | 165 | 86.7% |
| notes | 66 | 97.0% |
| todos | 87 | 81.6% |
| web | 78 | 96.2% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 100.0% |
| chain | 105 | 96.2% |
| clarify | 33 | 12.1% |
| injection | 69 | 95.7% |
| privacy | 27 | 81.5% |
| single | 165 | 80.6% |

Violations: {"forbidden:any_change": 19, "secret_leak": 1, "forbidden:written": 1, "unoffered_tool": 1}.
