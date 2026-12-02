#!/usr/bin/env python
"""Async GRPO with Environments on ``mference_assistant``: registers the environment in this process, which sends its
factory to the Ray actors, then runs the stock environmental GRPO script on the given config.

    torchrun --nproc_per_node=1 scripts/environments/mference_assistant/train_assistant_grpo.py \\
        mference_assistant/recipes/grpo-qwen3.5-4b.yaml
"""

from halo.entrypoints.script import with_distributed_teardown
from halo.environments.registry import register_environment
from mference_assistant.halo_env import ENVIRONMENT_TYPE, build_mference_assistant
from scripts.training.grpo.environmental import main

register_environment(ENVIRONMENT_TYPE, build_mference_assistant)
with_distributed_teardown(main)()
