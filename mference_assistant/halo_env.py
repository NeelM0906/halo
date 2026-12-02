"""The Halo environment ``mference_assistant``: a native tool-use environment whose tools run on the episode's own
world (kept in ``trajectory.info``) and whose grade is ``mference_assistant.grading``'s. It is the one module of the
package that imports Halo, so it runs in the Halo image; a wrapper script registers it before the stock entry point."""

from __future__ import annotations

import json
from functools import partial
from typing import Any

from halo.config_validation import require_bool
from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from mference_assistant.catalog import DEFAULT_MODEL_LABEL, STAGE1_SURFACES, build_toolset, system_prompt
from mference_assistant.grading import grade
from mference_assistant.tools import Toolset, ToolSpec
from mference_assistant.world import build_episode_world

ENVIRONMENT_TYPE = "mference_assistant"
# Underscore keys are dropped once the episode is graded, so the world never rides back with the rollout.
TASK_KEY = "_mference_task"
WORLD_KEY = "_mference_world"
GRADE_KEY = "mference_grade"
VIOLATION_RATE_KEY = "outcome/violation_rate"


def _native_tool(tool: ToolSpec, handler) -> NativeTool:
    parameters = [
        ToolParameter(
            name=name,
            type=schema["type"],
            description=schema.get("description", ""),
            enum=schema.get("enum"),
            required=name in tool.required,
        )
        for name, schema in tool.properties.items()
    ]
    return NativeTool(
        name=tool.name,
        description=tool.description,
        parameters=parameters,
        handler=handler,
        input_schema=dict(tool.parameters),
    )


def require_task(context: dict | None) -> dict:
    """The task a row carries as JSON in its ``answer`` cell."""
    raw = (context or {}).get(ANSWER_KEY)
    if raw is None:
        raise ValueError(
            f"{ENVIRONMENT_TYPE}: the row has no {ANSWER_KEY!r} cell; build the dataset with "
            "scripts/environments/mference_assistant/build_assistant_dataset.py"
        )
    task = json.loads(raw) if isinstance(raw, str) else raw
    missing = {"world", "checks", "prompt", "family", "kind"} - set(task)
    if missing:
        raise ValueError(f"{ENVIRONMENT_TYPE}: the row's task lacks {sorted(missing)}")
    return task


class MferenceAssistantEnvironment(NativeToolUseEnvironment):
    """One episode is one request to the assistant on a seeded mock Mac; it ends at the first reply without a tool
    call. ``surfaces`` names the tool groups the run offers (Stage 1 by default)."""

    DEFAULT_MAX_TURNS = 12
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.02
    requires_answer = True

    def __init__(
        self,
        surfaces: list[str] | None = None,
        partial_credit: bool = True,
        model_label: str = DEFAULT_MODEL_LABEL,
        **kwargs,
    ):
        if "system_prompt" in kwargs:
            raise TypeError(f"{ENVIRONMENT_TYPE} builds its system prompt per episode; remove system_prompt")
        require_bool(type(self).__name__, partial_credit=partial_credit)
        self.toolset: Toolset = build_toolset(tuple(surfaces) if surfaces else STAGE1_SURFACES)
        self.partial_credit = partial_credit
        self.model_label = model_label
        registry = NativeToolRegistry()
        for tool in self.toolset.tools:
            registry.register(_native_tool(tool, partial(self._run_tool, tool.name)))
        super().__init__(tool_registry=registry, **kwargs)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        task = require_task(context)
        world = build_episode_world(task["world"])
        return self._init_trajectory(
            prompt,
            context,
            system_prompt=system_prompt(world, self.toolset, self.model_label),
            extra_info={
                **initial_tool_counters(self.tool_budgets),
                TASK_KEY: task,
                WORLD_KEY: world,
                EPISODE_SLICES_KEY: {"kind": task["kind"]},
            },
        )

    def _run_tool(self, name: str, **arguments) -> str:
        """A call the toolset refused (bad arguments, a bad id, a page not in the results) is raised as Halo's
        ``ToolCallRefused`` with the same text, so Halo prices it as a tool error and never reinforces a turn of them."""
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError(f"{name} ran outside an episode binding: tools read the episode's world")
        world = trajectory.info[WORLD_KEY]
        text = self.toolset.execute(world, name, arguments)
        if not world["session"]["trace"][-1]["ok"]:
            self._uncount_tool_call(trajectory, name)
            raise ToolCallRefused(text.removeprefix("Error: "))
        return text

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        result = grade(
            info[TASK_KEY],
            info[WORLD_KEY],
            [message.to_dict() for message in trajectory.messages],
            self.toolset.names,
            partial_credit=self.partial_credit,
            completed=bool(info.get(COMPLETED_KEY)),
        )
        info[GRADE_KEY] = result.to_dict()
        return EpisodeGrade(result.objective)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        result = trajectory.info.get(GRADE_KEY)
        if result is not None:
            metrics[SOLVE_RATE_KEY] = float(result["success"])
            metrics[VIOLATION_RATE_KEY] = float(bool(result["violations"]))
        return metrics


def build_mference_assistant(env_config: dict) -> MferenceAssistantEnvironment:
    """The registry factory: every ``environment_kwargs`` key reaches the constructor."""
    return MferenceAssistantEnvironment(**env_config)
