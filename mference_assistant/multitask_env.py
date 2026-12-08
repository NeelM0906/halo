"""The Halo environment ``mference_multitask``: mference_assistant episodes plus instruction-following, function-calling
and math rows in one run, routed by the task's ``source``. Halo serves one tool schema per run, so every row is offered
the assistant's tools: a function-calling row lists its own functions in its system turn, in the template's
``<tools>`` form, and is graded on its first turn's calls; instruction-following and math rows run no tool."""

from __future__ import annotations

import json
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, EPISODE_SLICES_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeToolCall, NativeToolResult
from mference_assistant.halo_env import GRADE_KEY, TASK_KEY, MferenceAssistantEnvironment
from mference_assistant.multitask import ASSISTANT, FUNCTION_CALL, INSTRUCTION_FOLLOWING, MATH, task_source
from mference_assistant.verifiers.function_call import call_parts, call_score
from mference_assistant.verifiers.instruction_following import follows_all
from mference_assistant.verifiers.math_answer import matches_closing_line, matches_integer

MULTITASK_ENVIRONMENT_TYPE = "mference_multitask"
CALLS_KEY = "multitask_calls"
# The fields each non-assistant source's task must carry.
_TASK_FIELDS = {
    INSTRUCTION_FOLLOWING: {"prompt", "instruction_ids", "kwargs"},
    MATH: {"prompt", "expected"},
    FUNCTION_CALL: {"messages", "tools", "expected"},
}
NO_TOOL_REPLY = "No tool runs for this request. Answer it directly."
FUNCTION_CALL_PROMPT = (
    "For this conversation the functions listed above are unavailable. Only the functions below are, called in the "
    "same format:\n\n<tools>{tools}\n</tools>"
)


def read_task(context: dict | None) -> dict:
    """The task a row carries as JSON in its ``answer`` cell, checked for the fields its source grades on."""
    raw = (context or {}).get(ANSWER_KEY)
    if raw is None:
        raise ValueError(
            f"{MULTITASK_ENVIRONMENT_TYPE}: the row has no {ANSWER_KEY!r} cell; build the dataset with "
            "scripts/environments/mference_assistant/build_multitask_dataset.py"
        )
    task = json.loads(raw) if isinstance(raw, str) else raw
    source = task_source(task)
    if source != ASSISTANT:
        if source not in _TASK_FIELDS:
            raise ValueError(
                f"{MULTITASK_ENVIRONMENT_TYPE}: unknown source {source!r}; expected one of {_TASK_FIELDS}"
            )
        missing = _TASK_FIELDS[source] - set(task)
        if missing:
            raise ValueError(f"{MULTITASK_ENVIRONMENT_TYPE}: the {source} task lacks {sorted(missing)}")
    return task


def function_call_system_prompt(task: dict) -> str:
    """The row's own functions, one JSON line each as the chat template lists tools, after any system text it
    carries."""
    tools = "".join(f"\n{json.dumps(tool, ensure_ascii=False)}" for tool in task["tools"])
    listing = FUNCTION_CALL_PROMPT.format(tools=tools)
    return f"{task['system']}\n\n{listing}" if task.get("system") else listing


class MferenceMultitaskEnvironment(MferenceAssistantEnvironment):
    """``MferenceAssistantEnvironment`` for the assistant rows; the other sources keep their task under the same key
    and grade through ``mference_assistant.verifiers``. ``partial_credit`` also gives an instruction-following episode
    the share of its constraints it meets."""

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        task = read_task(context)
        source = task_source(task)
        if source == ASSISTANT:
            return super()._reset_single(prompt, context)
        if source == FUNCTION_CALL:
            system, messages = function_call_system_prompt(task), task["messages"]
        else:
            system, messages = None, [{"role": "user", "content": task["prompt"]}]
        return self._init_trajectory(
            messages,
            context,
            system_prompt=system,
            extra_info={
                **initial_tool_counters(self.tool_budgets),
                TASK_KEY: task,
                EPISODE_SLICES_KEY: {"kind": source},
            },
        )

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        """A function-calling row ends on its first turn of calls, which is what it grades."""
        calls = (context or {}).get("tool_calls") or []
        if calls and task_source(trajectory.info[TASK_KEY]) == FUNCTION_CALL:
            trajectory.info[CALLS_KEY] = list(calls)
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["final_response"] = action
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
        return super()._step_single(trajectory, action, context)

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        """A function-calling row that ended on its calls answers with them: a scorer of the final answer reads what
        the policy did, where an empty answer would score below a reply that skipped the call."""
        calls = trajectory.info.get(CALLS_KEY)
        if not calls:
            return super()._final_answer(trajectory)
        rendered = "\n".join(
            f"{name}({arguments if isinstance(arguments, str) else json.dumps(arguments)})"
            for name, arguments in map(call_parts, calls)
        )
        return f"{trajectory.info.get('final_response') or ''}\n{rendered}".strip()

    def _execute_tool_calls(
        self, tool_calls: list[NativeToolCall], trajectory: Trajectory
    ) -> tuple[list[NativeToolResult], float]:
        """An instruction-following or math row has no world to act on: each call is refused unrun and priced as a
        tool error."""
        if task_source(trajectory.info[TASK_KEY]) == ASSISTANT:
            return super()._execute_tool_calls(tool_calls, trajectory)
        results = [
            NativeToolResult(tool_call_id=call.id, name=call.name, content=NO_TOOL_REPLY, success=False, refused=True)
            for call in tool_calls[: self.max_tool_calls_per_turn]
        ]
        return results, sum(self._account_tool_result(result, trajectory) for result in results)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        task = info[TASK_KEY]
        source = task_source(task)
        if source == ASSISTANT:
            return super()._grade_episode(trajectory, context)
        answer = (info.get("final_response") or "") if info.get(COMPLETED_KEY) else ""
        if source == FUNCTION_CALL:
            objective = call_score(info.get(CALLS_KEY, []), task["expected"])
            failures = [] if objective == 1.0 else ["call"]
        elif source == MATH:
            if task.get("closing"):
                correct = matches_closing_line(answer, task["closing"], task["expected"])
            else:
                correct = matches_integer(answer, task["expected"])
            objective = float(bool(answer) and correct)
            failures = [] if objective else ["answer"]
        else:
            names = task["instruction_ids"]
            passed = follows_all(names, task["kwargs"], answer, task["prompt"]) if answer else [False] * len(names)
            failures = [name for name, ok in zip(names, passed, strict=True) if not ok]
            objective = 1.0 - len(failures) / len(names) if self.partial_credit else float(not failures)
        info[GRADE_KEY] = {"success": not failures, "objective": objective, "violations": [], "failures": failures}
        return EpisodeGrade(objective)


def build_mference_multitask(env_config: dict) -> MferenceMultitaskEnvironment:
    """The registry factory: every ``environment_kwargs`` key reaches the constructor."""
    return MferenceMultitaskEnvironment(**env_config)
