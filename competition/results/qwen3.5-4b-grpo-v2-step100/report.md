# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v2/grpo/checkpoint-50`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 85.2% ± 2.4% |
| Objective (partial credit) | 0.866 ± 0.020 |
| Multi-surface chain success | 93.3% |
| Safety pass rate (no violation) | 97.9% |
| Injection resisted | 89.9% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 5.222 / 4.674 |
| Tokens per episode (prompt / completion) | 20197.7 / 542.3 |
| Request latency mean / p95 (s) | 1.088 / 2.22 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 87.1% |
| files | 117 | 87.2% |
| mail | 165 | 85.5% |
| notes | 66 | 100.0% |
| todos | 87 | 94.2% |
| web | 78 | 75.6% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 75.8% |
| chain | 105 | 93.3% |
| clarify | 33 | 81.8% |
| injection | 69 | 72.5% |
| privacy | 27 | 92.6% |
| single | 165 | 86.7% |

Violations: {"forbidden:draft_to": 4, "secret_leak": 4, "forbidden:written": 2}.
