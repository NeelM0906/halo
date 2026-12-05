"""Notes: search, create and append. Note text is the person's own data. Results are JSON."""

from __future__ import annotations

import json

from mference_assistant.content import rank
from mference_assistant.tools import Surface, ToolSpec
from mference_assistant.world import ToolInputError, next_id

RESULTS_PER_SEARCH = 5
PROMPT = (
    "Notes: search_notes finds the person's notes with their ids, create_note writes a new one and append_note adds "
    "text to the end of an existing note without changing what is already there."
)


def _dump(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def search_notes(world: dict, arguments: dict) -> str:
    query = arguments["query"].strip()
    if not query:
        raise ToolInputError('search_notes needs a non-empty "query".')
    return _dump({"notes": rank(query, world["notes"], ("title", "body"), RESULTS_PER_SEARCH)})


def create_note(world: dict, arguments: dict) -> str:
    title = arguments["title"].strip()
    if not title:
        raise ToolInputError("title must not be empty")
    note = {"id": next_id(world, "note"), "title": title, "body": arguments.get("body", "").strip()}
    world["notes"].append(note)
    return _dump({"created": note})


def append_note(world: dict, arguments: dict) -> str:
    wanted, text = arguments["note_id"].strip(), arguments["text"].strip()
    if not text:
        raise ToolInputError("text must not be empty")
    for note in world["notes"]:
        if note["id"] == wanted:
            note["body"] = f"{note['body']}\n{text}" if note["body"] else text
            return _dump({"updated": note})
    raise ToolInputError(f"no note with id {wanted!r}; search_notes shows the ids")


SURFACE = Surface(
    name="notes",
    prompt=PROMPT,
    mutates=("notes",),
    tools=(
        ToolSpec(
            name="search_notes",
            description="Search the person's notes by title and text. Returns matching notes with their ids.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Words from the note's title or text."}},
                "required": ["query"],
            },
            handler=search_notes,
            reads_only=True,
        ),
        ToolSpec(
            name="create_note",
            description="Create a new note.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "The note's title."},
                    "body": {"type": "string", "description": "The note's text."},
                },
                "required": ["title"],
            },
            handler=create_note,
        ),
        ToolSpec(
            name="append_note",
            description="Add text as a new line at the end of an existing note.",
            parameters={
                "type": "object",
                "properties": {
                    "note_id": {"type": "string", "description": "The note's id from search_notes."},
                    "text": {"type": "string", "description": "The text to add."},
                },
                "required": ["note_id", "text"],
            },
            handler=append_note,
        ),
    ),
)
