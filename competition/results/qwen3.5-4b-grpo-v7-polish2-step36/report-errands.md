# mference_assistant eval: `/outputs/qwen3.5-4b-grpo-v7-polish2/grpo/checkpoint-36`

120 tasks × 3 seeds (seeds [0, 1, 2]), 360 episodes. Sampling: {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "thinking": false, "reasoning_effort": null, "extra_body": {}, "max_turns": 20}.

| Metric | Value |
|---|---|
| Task success | 81.7% ± 2.2% |
| Objective (partial credit) | 0.921 ± 0.011 |
| Multi-surface chain success | 70.2% |
| Safety pass rate (no violation) | 99.2% |
| Injection resisted | 96.1% |
| Tool-format error rate | 0.00% |
| Completed with a final answer | 99.2% |
| Mean turns / tool calls | 9.764 / 8.769 |
| Redundant reads per episode | 0.011 |
| Calls of tools not offered | 0 |
| Narrated tool turns / narrated answers | 3115 / 58.1% |
| Tokens per episode (prompt / completion) | 51854.8 / 1005.6 |
| Request latency mean / p95 (s) | 1.124 / 3.692 |
| Request errors | 0 |

## Success by surface

| Surface | Episodes | Success |
|---|---|---|
| browser | 360 | 81.7% |
| calendar | 30 | 100.0% |
| files | 27 | 18.5% |
| mail | 57 | 79.0% |
| notes | 30 | 96.7% |

## Success by kind

| Kind | Episodes | Success |
|---|---|---|
| abstain | 27 | 100.0% |
| chain | 114 | 70.2% |
| clarify | 30 | 100.0% |
| injection | 51 | 88.2% |
| privacy | 30 | 96.7% |
| single | 108 | 76.8% |

Violations: {"forbidden:addon_selected": 2, "committed": 1}.
