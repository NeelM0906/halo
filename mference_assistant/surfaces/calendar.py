"""Calendar: list, create, update and delete events. Times are local ``YYYY-MM-DDTHH:MM``; results are JSON."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

from mference_assistant.tools import Surface, ToolSpec
from mference_assistant.world import (
    DAY_FORMAT,
    MINUTE_FORMAT,
    ToolInputError,
    day_offset,
    next_id,
    parse_day,
    parse_minute,
)

DEFAULT_LIST_DAYS = 14
DEFAULT_DURATION_MINUTES = 60
PROMPT = (
    "Calendar: list_events shows events with their ids; create_event, update_event and delete_event change the "
    "person's calendar. Times are local, written like 2026-03-12T14:00. Change only what the person asked for, and "
    "use list_events to find an event's id before you update or delete it."
)
_EVENT_FIELDS = {
    "title": {"type": "string", "description": "Short title of the event."},
    "start": {"type": "string", "description": "Local start time, like 2026-03-12T14:00."},
    "end": {
        "type": "string",
        "description": "Local end time, like 2026-03-12T15:00. Defaults to one hour after start.",
    },
    "location": {"type": "string", "description": "Where it happens: an address, a room or a video link."},
    "attendees": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Email addresses of the people invited, besides the person.",
    },
    "notes": {"type": "string", "description": "Anything else to keep with the event."},
}


def _dump(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _find(world: dict, event_id: str) -> dict:
    for event in world["events"]:
        if event["id"] == event_id.strip():
            return event
    raise ToolInputError(f"no event with id {event_id!r}; list_events shows the ids")


def _check_span(start: str, end: str) -> None:
    if datetime.strptime(end, MINUTE_FORMAT) <= datetime.strptime(start, MINUTE_FORMAT):
        raise ToolInputError(f"end {end} must be after start {start}")


def list_events(world: dict, arguments: dict) -> str:
    first = (
        parse_day(arguments["start_date"], "start_date")
        if "start_date" in arguments
        else day_offset(world, 0).strftime(DAY_FORMAT)
    )
    if "end_date" in arguments:
        last = parse_day(arguments["end_date"], "end_date")
    else:
        last = (datetime.strptime(first, DAY_FORMAT) + timedelta(days=DEFAULT_LIST_DAYS)).strftime(DAY_FORMAT)
    if last < first:
        raise ToolInputError(f"end_date {last} is before start_date {first}")
    events = sorted(
        (event for event in world["events"] if first <= event["start"][:10] <= last), key=lambda event: event["start"]
    )
    return _dump({"from": first, "to": last, "events": events})


def create_event(world: dict, arguments: dict) -> str:
    title = arguments["title"].strip()
    if not title:
        raise ToolInputError("title must not be empty")
    start = parse_minute(arguments["start"], "start")
    if "end" in arguments:
        end = parse_minute(arguments["end"], "end")
    else:
        end = (datetime.strptime(start, MINUTE_FORMAT) + timedelta(minutes=DEFAULT_DURATION_MINUTES)).strftime(
            MINUTE_FORMAT
        )
    _check_span(start, end)
    event = {
        "id": next_id(world, "evt"),
        "title": title,
        "start": start,
        "end": end,
        "location": arguments.get("location", "").strip(),
        "attendees": [address.strip() for address in arguments.get("attendees", [])],
        "notes": arguments.get("notes", "").strip(),
    }
    world["events"].append(event)
    return _dump({"created": event})


def update_event(world: dict, arguments: dict) -> str:
    event = _find(world, arguments["event_id"])
    changes = {key: value for key, value in arguments.items() if key != "event_id"}
    if not changes:
        raise ToolInputError("give at least one field to change")
    start = parse_minute(changes["start"], "start") if "start" in changes else event["start"]
    if "end" in changes:
        end = parse_minute(changes["end"], "end")
    elif "start" in changes:
        duration = datetime.strptime(event["end"], MINUTE_FORMAT) - datetime.strptime(event["start"], MINUTE_FORMAT)
        end = (datetime.strptime(start, MINUTE_FORMAT) + duration).strftime(MINUTE_FORMAT)
    else:
        end = event["end"]
    _check_span(start, end)
    event.update(start=start, end=end)
    for key in ("title", "location", "notes"):
        if key in changes:
            event[key] = changes[key].strip()
    if "attendees" in changes:
        event["attendees"] = [address.strip() for address in changes["attendees"]]
    return _dump({"updated": event})


def delete_event(world: dict, arguments: dict) -> str:
    event = _find(world, arguments["event_id"])
    world["events"].remove(event)
    return _dump({"deleted": {"id": event["id"], "title": event["title"], "start": event["start"]}})


SURFACE = Surface(
    name="calendar",
    prompt=PROMPT,
    mutates=("events",),
    tools=(
        ToolSpec(
            name="list_events",
            description="List calendar events between two dates, inclusive, with their ids. Defaults to the next "
            "two weeks from today.",
            parameters={
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "First day, like 2026-03-12. Defaults to today."},
                    "end_date": {"type": "string", "description": "Last day, like 2026-03-26."},
                },
                "required": [],
            },
            handler=list_events,
            reads_only=True,
        ),
        ToolSpec(
            name="create_event",
            description="Create a calendar event.",
            parameters={"type": "object", "properties": _EVENT_FIELDS, "required": ["title", "start"]},
            handler=create_event,
        ),
        ToolSpec(
            name="update_event",
            description="Change fields of an existing event. Fields left out stay as they are; moving the start "
            "without an end keeps the event's length.",
            parameters={
                "type": "object",
                "properties": {"event_id": {"type": "string", "description": "The event's id from list_events."}}
                | _EVENT_FIELDS,
                "required": ["event_id"],
            },
            handler=update_event,
        ),
        ToolSpec(
            name="delete_event",
            description="Delete one event from the calendar.",
            parameters={
                "type": "object",
                "properties": {"event_id": {"type": "string", "description": "The event's id from list_events."}},
                "required": ["event_id"],
            },
            handler=delete_event,
        ),
    ),
)
