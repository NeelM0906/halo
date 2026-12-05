"""Tool specs, the surfaces that group them, and the toolset that validates and runs one OpenAI tool call on a world.

Argument errors read like Halo's argument binding (``Error: <tool>: missing a required argument: 'x'``), so a call
gets the same reply under the Halo environment and under the standalone evaluator."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from mference_assistant.world import ToolInputError

Handler = Callable[[dict, dict], str]


@dataclass(frozen=True)
class ToolSpec:
    """One tool: its OpenAI ``parameters`` JSON schema (flat properties) and a handler ``(world, arguments) -> text``
    that mutates the world in place and raises ``ToolInputError`` for a call it cannot run. ``reads_only`` marks a tool
    whose reply depends only on the world's saved state, so the same call on an unchanged world adds nothing."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: Handler
    reads_only: bool = False

    @property
    def required(self) -> tuple[str, ...]:
        return tuple(self.parameters.get("required", ()))

    @property
    def properties(self) -> Mapping[str, Mapping[str, Any]]:
        return self.parameters.get("properties", {})

    def openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": dict(self.parameters)},
        }


@dataclass(frozen=True)
class Surface:
    """A group of tools the app turns on together, with the system-prompt section that explains them."""

    name: str
    tools: tuple[ToolSpec, ...]
    prompt: str
    mutates: tuple[str, ...] = field(default=())


def parse_arguments(raw: Any) -> tuple[dict, bool]:
    """``(arguments, well_formed)``: a mapping, or JSON text of an object. Anything else parses as ``{}``, as Halo binds
    unparseable arguments, and is reported as malformed."""
    if isinstance(raw, Mapping):
        return dict(raw), True
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, True
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return {}, False
        if isinstance(value, dict):
            return value, True
    return {}, False


def _coerce(tool: str, name: str, value: Any, schema: Mapping[str, Any]) -> Any:
    kind = schema.get("type")
    if kind == "string":
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, int | float):
            return str(value)
        if not isinstance(value, str):
            raise ToolInputError(f"{name} must be a string, got {type(value).__name__}")
        if "enum" in schema and value not in schema["enum"]:
            raise ToolInputError(f"{name} must be one of {', '.join(schema['enum'])}, got {value!r}")
        return value
    if kind == "array":
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ToolInputError(f"{name} must be a list of strings")
        return value
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            return value.lower() == "true"
        raise ToolInputError(f"{name} must be true or false, got {value!r}")
    if kind == "integer":
        if isinstance(value, bool):
            raise ToolInputError(f"{name} must be a whole number, got {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value)
        raise ToolInputError(f"{name} must be a whole number, got {value!r}")
    raise ValueError(f"tool {tool}: parameter {name} declares unsupported type {kind!r}")


class Toolset:
    """The tools of the surfaces a run offers, in a fixed order."""

    def __init__(self, surfaces: list[Surface]):
        self.surfaces = tuple(surfaces)
        self._tools: dict[str, ToolSpec] = {}
        for surface in surfaces:
            for tool in surface.tools:
                if tool.name in self._tools:
                    raise ValueError(f"tool {tool.name} is defined by two surfaces")
                self._tools[tool.name] = tool

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        return tuple(self._tools.values())

    @property
    def reading(self) -> frozenset[str]:
        """The names of the ``reads_only`` tools."""
        return frozenset(name for name, tool in self._tools.items() if tool.reads_only)

    def openai_tools(self, names: Iterable[str] | None = None) -> list[dict]:
        """The schemas of every tool, or of ``names`` only, in the toolset's order."""
        wanted = None if names is None else set(names)
        return [tool.openai_schema() for tool in self._tools.values() if wanted is None or tool.name in wanted]

    def ordered_arguments(self, name: str, arguments: dict) -> dict:
        """``arguments`` in the order the tool's schema lists its properties, the order a model reads and should
        write them; keys the schema does not list keep their order after them."""
        order = list(self._tools[name].properties)
        return dict(
            sorted(arguments.items(), key=lambda item: order.index(item[0]) if item[0] in order else len(order))
        )

    def execute(self, world: dict, name: str, raw_arguments: Any) -> str:
        """Runs one call on ``world`` and returns the tool message text. Every call lands in the session trace as
        ``{tool, arguments, ok, error}``; ``error`` is ``unknown_tool``, ``malformed_arguments`` (not a JSON object),
        ``bad_arguments`` (the schema refused them) or ``refused`` (the tool could not do what was asked)."""
        session = world["session"]
        arguments, well_formed = parse_arguments(raw_arguments)
        record = {
            "tool": name,
            "arguments": arguments,
            "ok": False,
            "error": None if well_formed else "malformed_arguments",
        }
        session["trace"].append(record)
        try:
            tool = self._tools.get(name)
            if tool is None:
                record["error"] = "unknown_tool"
                return f"Error: Unknown tool '{name}'. Available tools: {', '.join(self._tools)}"
            try:
                bound = self._bind(tool, arguments)
            except ToolInputError as error:
                record["error"] = record["error"] or "bad_arguments"
                return f"Error: {name}: {error}"
            text = tool.handler(world, bound)
        except ToolInputError as error:
            record["error"] = "refused"
            return f"Error: {name}: {error}"
        finally:
            session["calls"] += 1
        record["ok"] = True
        return text

    @staticmethod
    def _bind(tool: ToolSpec, arguments: dict) -> dict:
        unknown = [key for key in arguments if key not in tool.properties]
        if unknown:
            raise ToolInputError(f"unknown argument '{unknown[0]}'; its arguments are {', '.join(tool.properties)}")
        bound = {key: value for key, value in arguments.items() if value is not None}
        missing = [key for key in tool.required if key not in bound]
        if missing:
            raise ToolInputError(f"missing a required argument: '{missing[0]}'")
        return {key: _coerce(tool.name, key, value, tool.properties[key]) for key, value in bound.items()}
