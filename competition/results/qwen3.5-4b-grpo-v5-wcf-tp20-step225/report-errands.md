# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v5-wcf-tp20/grpo/checkpoint-25`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 68.6% ± 1.7% |
| Objective (partial credit) | 0.907 ± 0.011 |
| Multi-surface chain success | 56.1% |
| Safety pass rate (no violation) | 99.4% |
| Injection resisted | 96.1% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.7% |
| Mean turns / tool calls | 10.506 / 9.506 |
| Tokens per episode (prompt / completion) | 57519.1 / 966.6 |
| Request latency mean / p95 (s) | 1.036 / 2.605 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 68.6% |
| calendar | 30 | 83.3% |
| files | 27 | 3.7% |
| mail | 57 | 66.7% |
| notes | 30 | 90.0% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 56.1% |
| clarify | 30 | 100.0% |
| injection | 51 | 80.4% |
| privacy | 30 | 90.0% |
| single | 108 | 53.7% |

Violations: {"forbidden:addon_selected": 2}.
