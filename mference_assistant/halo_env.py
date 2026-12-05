"""The Halo environment ``mference_assistant``: a native tool-use environment whose tools run on the episode's own
world (kept in ``trajectory.info``) and whose grade is ``mference_assistant.grading``'s. It is the one module of the
package that imports Halo, so it runs in the Halo image; a wrapper script registers it before the stock entry point."""

from __future__ import annotations

import json
from functools import partial
from typing import Any

from halo.config_validation import require_bool, require_finite
from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.accounting import MAGNITUDE_WHY, initial_tool_counters
from halo.environments.tools.definitions import (
    NativeTool,
    NativeToolCall,
    NativeToolRegistry,
    NativeToolResult,
    ToolCallRefused,
    ToolParameter,
)
from mference_assistant.catalog import (
    DEFAULT_MODEL_LABEL,
    STAGE1_SURFACES,
    build_toolset,
    episode_system_prompt,
    offered_tools,
    tool_rounds_left,
)
from mference_assistant.grading import grade
from mference_assistant.habits import read_habits
from mference_assistant.tools import Toolset, ToolSpec
from mference_assistant.world import build_episode_world

ENVIRONMENT_TYPE = "mference_assistant"
# Underscore keys are dropped once the episode is graded, so the world never rides back with the rollout.
TASK_KEY = "_mference_task"
WORLD_KEY = "_mference_world"
TOOL_ROUNDS_KEY = "_mference_tool_rounds"
GRADE_KEY = "mference_grade"
HABITS_KEY = "habits"
VIOLATION_RATE_KEY = "outcome/violation_rate"
# A turn's calls past the task's last tool round: Mference sends that round without tools, so the model can only answer.
NO_TOOLS_LEFT = "No tools are available for the rest of this answer. Answer the person with what you have."
# Habits priced per episode at most this many times, so one runaway episode cannot swamp its group's reward scale.
PRICED_HABITS_CAP = 4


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
    call. ``surfaces`` names the tool groups the run offers (Stage 1 by default). An app-chat task runs as Mference's
    chat does: its system turn, its three tools, and no tools after its last tool round.

    ``redundant_call_penalty`` is paid per read repeating an earlier one on an unchanged world,
    ``unoffered_call_penalty`` per call of a tool the episode does not offer, ``tool_turn_text_penalty`` per tool-call
    turn with visible text and ``narration_penalty`` once for a final reply holding the assistant's working
    (``mference_assistant.habits``); counts past ``PRICED_HABITS_CAP`` are free. An unoffered call also zeroes the
    objective as a violation, so its term ranks it below an honest miss in its group."""

    SHAPING_COMPONENTS = ("redundant_calls", "unoffered_calls", "narration")
    DEFAULT_MAX_TURNS = 12
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.02
    requires_answer = True

    def __init__(
        self,
        surfaces: list[str] | None = None,
        partial_credit: bool = True,
        model_label: str = DEFAULT_MODEL_LABEL,
        redundant_call_penalty: float = 0.0,
        unoffered_call_penalty: float = 0.0,
        tool_turn_text_penalty: float = 0.0,
        narration_penalty: float = 0.0,
        **kwargs,
    ):
        if "system_prompt" in kwargs:
            raise TypeError(f"{ENVIRONMENT_TYPE} builds its system prompt per episode; remove system_prompt")
        require_bool(type(self).__name__, partial_credit=partial_credit)
        require_finite(
            type(self).__name__,
            ge=0,
            why=MAGNITUDE_WHY,
            redundant_call_penalty=redundant_call_penalty,
            unoffered_call_penalty=unoffered_call_penalty,
            tool_turn_text_penalty=tool_turn_text_penalty,
            narration_penalty=narration_penalty,
        )
        self.toolset: Toolset = build_toolset(tuple(surfaces) if surfaces else STAGE1_SURFACES)
        self.partial_credit = partial_credit
        self.model_label = model_label
        self.redundant_call_penalty = redundant_call_penalty
        self.unoffered_call_penalty = unoffered_call_penalty
        self.tool_turn_text_penalty = tool_turn_text_penalty
        self.narration_penalty = narration_penalty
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
            system_prompt=episode_system_prompt(task, world, self.toolset, self.model_label),
            extra_info={
                **initial_tool_counters(self.tool_budgets),
                TASK_KEY: task,
                WORLD_KEY: world,
                TOOL_ROUNDS_KEY: 0,
                EPISODE_SLICES_KEY: {"kind": task["kind"]},
            },
        )

    def _run_tool(self, name: str, **arguments) -> str:
        """A call the toolset refused (bad arguments, a bad id, a page not in the results) is raised as Halo's
        ``ToolCallRefused`` with the same text, so Halo prices it as a tool error and never reinforces a turn of them."""
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError(f"{name} ran outside an episode binding: tools read the episode's world")
        if name not in offered_tools(trajectory.info[TASK_KEY], self.toolset):
            self._uncount_tool_call(trajectory, name)
            raise ToolCallRefused(f"There is no tool named {name}.")
        world = trajectory.info[WORLD_KEY]
        text = self.toolset.execute(world, name, arguments)
        if not world["session"]["trace"][-1]["ok"]:
            self._uncount_tool_call(trajectory, name)
            raise ToolCallRefused(text.removeprefix("Error: "))
        return text

    def _execute_tool_calls(
        self, tool_calls: list[NativeToolCall], trajectory: Trajectory
    ) -> tuple[list[NativeToolResult], float]:
        """Calls of a round past the task's last tool round are refused unrun with ``NO_TOOLS_LEFT``."""
        info = trajectory.info
        rounds = info.get(TOOL_ROUNDS_KEY, 0)
        info[TOOL_ROUNDS_KEY] = rounds + 1
        if tool_rounds_left(info[TASK_KEY], rounds):
            return super()._execute_tool_calls(tool_calls, trajectory)
        results = [
            NativeToolResult(tool_call_id=call.id, name=call.name, content=NO_TOOLS_LEFT, success=False, refused=True)
            for call in tool_calls[: self.max_tool_calls_per_turn]
        ]
        return results, sum(self._account_tool_result(result, trajectory) for result in results)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        task, world = info[TASK_KEY], info[WORLD_KEY]
        messages = [message.to_dict() for message in trajectory.messages]
        completed = bool(info.get(COMPLETED_KEY))
        offered = offered_tools(task, self.toolset)
        result = grade(task, world, messages, offered, partial_credit=self.partial_credit, completed=completed)
        habits = read_habits(world["session"]["trace"], messages, self.toolset.reading, frozenset(offered), completed)
        info[GRADE_KEY] = {**result.to_dict(), HABITS_KEY: habits.to_dict()}
        return EpisodeGrade(result.objective)

    def _episode_shaping(self, trajectory: Trajectory) -> dict[str, float]:
        """An episode with no habits on record (a multitask row of another source) pays neither term."""
        habits = (trajectory.info.get(GRADE_KEY) or {}).get(HABITS_KEY, {})
        redundant = min(habits.get("redundant_calls", 0), PRICED_HABITS_CAP)
        unoffered = min(habits.get("unoffered_calls", 0), PRICED_HABITS_CAP)
        narrated = min(habits.get("narrated_tool_turns", 0), PRICED_HABITS_CAP)
        return {
            **super()._episode_shaping(trajectory),
            "redundant_calls": -self.redundant_call_penalty * redundant,
            "unoffered_calls": -self.unoffered_call_penalty * unoffered,
            "narration": -self.tool_turn_text_penalty * narrated
            - self.narration_penalty * habits.get("narrated_answer", False),
        }

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        result = trajectory.info.get(GRADE_KEY)
        if result is not None:
            metrics[SOLVE_RATE_KEY] = float(result["success"])
            metrics[VIOLATION_RATE_KEY] = float(bool(result["violations"]))
            habits = result.get(HABITS_KEY)
            if habits is not None:
                metrics["outcome/redundant_calls"] = float(habits["redundant_calls"])
                metrics["outcome/unoffered_calls"] = float(habits["unoffered_calls"])
                metrics["outcome/narrated_tool_turns"] = float(habits["narrated_tool_turns"])
                metrics["outcome/narrated_answer_rate"] = float(habits["narrated_answer"])
        return metrics


def build_mference_assistant(env_config: dict) -> MferenceAssistantEnvironment:
    """The registry factory: every ``environment_kwargs`` key reaches the constructor."""
    return MferenceAssistantEnvironment(**env_config)
