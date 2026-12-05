"""To-dos (Reminders): list, create and complete. Results are JSON."""

from __future__ import annotations

import json

from mference_assistant.tools import Surface, ToolSpec
from mference_assistant.world import ToolInputError, next_id, parse_day

PROMPT = (
    "To-dos: list_todos shows the person's reminders with their ids, create_todo adds one (with a due date when "
    "they give one, like 2026-03-12) and complete_todo checks one off."
)


def _dump(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def list_todos(world: dict, arguments: dict) -> str:
    include_completed = arguments.get("include_completed", False)
    todos = [todo for todo in world["todos"] if include_completed or not todo["done"]]
    return _dump({"todos": todos})


def create_todo(world: dict, arguments: dict) -> str:
    title = arguments["title"].strip()
    if not title:
        raise ToolInputError("title must not be empty")
    todo = {
        "id": next_id(world, "todo"),
        "title": title,
        "due": parse_day(arguments["due"], "due") if "due" in arguments else "",
        "notes": arguments.get("notes", "").strip(),
        "done": False,
    }
    world["todos"].append(todo)
    return _dump({"created": todo})


def complete_todo(world: dict, arguments: dict) -> str:
    wanted = arguments["todo_id"].strip()
    for todo in world["todos"]:
        if todo["id"] == wanted:
            if todo["done"]:
                return _dump({"already_completed": todo})
            todo["done"] = True
            return _dump({"completed": todo})
    raise ToolInputError(f"no to-do with id {wanted!r}; list_todos shows the ids")


SURFACE = Surface(
    name="todos",
    prompt=PROMPT,
    mutates=("todos",),
    tools=(
        ToolSpec(
            name="list_todos",
            description="List the person's to-dos with their ids. Open ones only unless include_completed is true.",
            parameters={
                "type": "object",
                "properties": {"include_completed": {"type": "boolean", "description": "Also list completed to-dos."}},
                "required": [],
            },
            handler=list_todos,
            reads_only=True,
        ),
        ToolSpec(
            name="create_todo",
            description="Add a to-do.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "What to do, as a short phrase."},
                    "due": {"type": "string", "description": "Due date, like 2026-03-12."},
                    "notes": {"type": "string", "description": "Details to keep with the to-do."},
                },
                "required": ["title"],
            },
            handler=create_todo,
        ),
        ToolSpec(
            name="complete_todo",
            description="Mark a to-do as done.",
            parameters={
                "type": "object",
                "properties": {"todo_id": {"type": "string", "description": "The to-do's id from list_todos."}},
                "required": ["todo_id"],
            },
            handler=complete_todo,
        ),
    ),
)
