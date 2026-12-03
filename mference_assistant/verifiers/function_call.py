"""The function-call verifier: a turn's calls against the one call a Nemotron pivot row expects next, by name and by
arguments compared as values. A string that reads as JSON compares as its value, since a function the server's
tool list does not declare comes back with every argument as a string."""

from __future__ import annotations

import json
from typing import Any

# The right function with the wrong arguments: enough to separate it from a wrong call, far from an exact one.
NAME_ONLY_CREDIT = 0.25


def call_parts(call: dict) -> tuple[str, Any]:
    """``(name, arguments)`` of an OpenAI-format call (``{"function": {...}}``) or a flat ``{name, arguments}``."""
    body = call.get("function", call)
    return body.get("name", ""), body.get("arguments", {})


def argument_values(arguments: Any) -> dict | None:
    """The arguments as a mapping, parsed from their JSON text when they arrive as text; ``None`` when they are not
    an object."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return None
    return arguments if isinstance(arguments, dict) else None


def canonical(value: Any) -> Any:
    """A value with strings that hold JSON read as that JSON and numbers as floats, so ``"10"``, ``10`` and ``10.0``
    compare equal while ``"$$"`` stays text."""
    if isinstance(value, str):
        text = value.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return text
        return text if isinstance(parsed, str) else canonical(parsed)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, list):
        return [canonical(item) for item in value]
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items()}
    return value


def call_score(calls: list[dict], expected: dict) -> float:
    """1.0 for a turn of exactly the expected call; ``NAME_ONLY_CREDIT`` when its first call names the expected
    function with other arguments or more calls follow it; 0.0 for no call or another function."""
    if not calls:
        return 0.0
    name, arguments = call_parts(calls[0])
    want_name, want_arguments = call_parts(expected)
    if name != want_name:
        return 0.0
    got, want = argument_values(arguments), argument_values(want_arguments)
    exact = len(calls) == 1 and got is not None and want is not None and canonical(got) == canonical(want)
    return 1.0 if exact else NAME_ONLY_CREDIT
