#!/usr/bin/env python
"""Halo's own environment evaluator on ``mference_assistant``: registers the environment, then runs the stock eval
script, so a trained policy can be scored under its run's rollout contract (``--training_config``).

    python scripts/environments/mference_assistant/eval_assistant_env.py --env_type mference_assistant \\
        --dataset data/mference_assistant/eval.jsonl --split train --base_url http://localhost:8000/v1 \\
        --model Qwen/Qwen3.5-4B --num_examples 0 --num_samples 3
"""

from halo.environments.registry import register_environment
from mference_assistant.halo_env import ENVIRONMENT_TYPE, build_mference_assistant
from scripts.environments.inference.eval_env import main

register_environment(ENVIRONMENT_TYPE, build_mference_assistant)
main()
