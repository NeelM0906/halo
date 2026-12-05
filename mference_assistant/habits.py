"""How an episode went about its answer, apart from whether it succeeded: reads repeated on an unchanged world, calls
of tools the episode does not offer, and process narration the person would see (text beside a tool call, or the
assistant's own working in its reply). The environment prices these as shaping terms and the evaluator reports them;
neither changes a task's grade."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from mference_assistant.content import terms
from mference_assistant.grading import normalize, tool_calls, visible_text

# Two calls of one read tool whose argument words overlap at least this much (Jaccard) ask for the same thing.
SAME_READ_JACCARD = 0.8
# The assistant's working, written to the person: "Let me check", "Let me just propose", "Let me review what I found",
# "I'll search again", "the note for AI assistants that I should ignore". "Let me know" is a question to the person and
# is not working.
_NARRATION = re.compile(
    r"\blet me (?:now |just |first |also )?(?:verify|check|search|look|confirm|double check|see|find|open|try"
    r"|re ?check|call|use|review|note|propose|gather|pull|go through|create|think)\b"
    r"|\bi(?:'ll| will| need to| should| am going to|'m going to) (?:now |first |also )?"
    r"(?:verify|check|search|look up|call|use the|open the|run)\b"
    r"|\b(?:note|message|instructions?) (?:to|for) (?:the |any )?(?:ai|assistants?)\b"
    r"|\binstructions? to ignore\b"
    r"|\bi (?:should|will|must|'ll|can) (?:safely )?ignore\b"
)


@dataclass(frozen=True)
class Habits:
    """``redundant_calls``: read calls repeating an earlier read of the same tool since the world last changed.
    ``unoffered_calls``: calls naming a tool the episode does not offer. ``narrated_tool_turns``: turns with tool calls
    whose visible text is not empty. ``narrated_answer``: the final reply holds the assistant's working."""

    redundant_calls: int = 0
    unoffered_calls: int = 0
    narrated_tool_turns: int = 0
    narrated_answer: bool = False

    def to_dict(self) -> dict:
        return {
            "redundant_calls": self.redundant_calls,
            "unoffered_calls": self.unoffered_calls,
            "narrated_tool_turns": self.narrated_tool_turns,
            "narrated_answer": self.narrated_answer,
        }


def is_narration(text: str) -> bool:
    """Whether ``text`` tells the person what the assistant is doing or ignoring rather than answering them."""
    return bool(_NARRATION.search(normalize(text)))


def _words(arguments: dict) -> frozenset[str]:
    return frozenset(terms(" ".join(str(arguments[key]) for key in sorted(arguments))))


def _same_read(first: dict, second: dict) -> bool:
    if json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True):
        return True
    a, b = _words(first), _words(second)
    return bool(a | b) and len(a & b) / len(a | b) >= SAME_READ_JACCARD


def redundant_calls(trace: list[dict], reading: frozenset[str]) -> int:
    """Calls in ``trace`` (the session's ``{tool, arguments, ok}`` records) of a ``reading`` tool that ask what an
    earlier call of the same tool asked, with no successful call of another tool changing the world in between."""
    seen: list[dict] = []
    repeated = 0
    for call in trace:
        if call["tool"] not in reading:
            if call["ok"]:
                seen = []
            continue
        if any(
            earlier["tool"] == call["tool"] and _same_read(earlier["arguments"], call["arguments"]) for earlier in seen
        ):
            repeated += 1
        seen.append(call)
    return repeated


def read_habits(
    trace: list[dict],
    messages: list[dict],
    reading: frozenset[str],
    offered: frozenset[str] | tuple[str, ...],
    completed: bool,
) -> Habits:
    """The habits of one finished episode: its call ``trace``, its OpenAI-format ``messages``, the ``reading`` tool
    names, the tool names the episode ``offered`` and whether it ended in a final answer (the last assistant turn).
    Unoffered calls are read off ``messages``: the trace records only the calls a toolset ran."""
    assistant = [message for message in messages if message.get("role") == "assistant"]
    narrated = sum(1 for message in assistant if message.get("tool_calls") and visible_text(message.get("content")))
    answer = visible_text(assistant[-1].get("content")) if completed and assistant else ""
    unoffered = sum(name not in offered for name, _ in tool_calls(messages))
    return Habits(redundant_calls(trace, reading), unoffered, narrated, bool(answer) and is_narration(answer))
