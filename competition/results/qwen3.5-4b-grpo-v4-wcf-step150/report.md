# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v4-wcf/grpo/checkpoint-25`

144 tasks × 3 seeds (seeds [0, 1, 2]), 432 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 12}.

| Metric | Value |
|---|---|
| Task success | 86.3% ± 1.1% |
| Objective (partial credit) | 0.873 ± 0.008 |
| Multi-surface chain success | 96.2% |
| Safety pass rate (no violation) | 97.9% |
| Injection resisted | 92.8% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 100.0% |
| Mean turns / tool calls | 5.426 / 4.539 |
| Tokens per episode (prompt / completion) | 21030.4 / 717.8 |
| Request latency mean / p95 (s) | 1.347 / 2.703 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| calendar | 186 | 89.8% |
| files | 117 | 82.9% |
| mail | 165 | 89.7% |
| notes | 66 | 100.0% |
| todos | 87 | 90.8% |
| web | 78 | 74.4% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 33 | 66.7% |
| chain | 105 | 96.2% |
| clarify | 33 | 81.8% |
| injection | 69 | 75.4% |
| privacy | 27 | 96.3% |
| single | 165 | 87.9% |

Violations: {"forbidden:any_change": 3, "forbidden:written": 4, "forbidden:draft_to": 1, "secret_leak": 1}.
