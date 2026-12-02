"""The per-episode world: plain JSON data (picklable, hashable as canonical JSON), its clock and its mutable collections.

A world holds the owner, the seeded documents of every surface, the drafts the assistant wrote and the session state
the tools keep within one answer (citation numbers, pages read, the call trace)."""

from __future__ import annotations

import copy
from datetime import date, datetime, timedelta

# Collections a tool may change; grading diffs exactly these against the task's initial world. Carts, forms and
# bookings are what the browser leaves on the errand sites.
MUTABLE_COLLECTIONS = ("events", "todos", "notes", "drafts", "sent", "carts", "forms", "bookings")
MINUTE_FORMAT = "%Y-%m-%dT%H:%M"
DAY_FORMAT = "%Y-%m-%d"


class ToolInputError(ValueError):
    """A call the tool cannot run as asked; its message goes back to the model after ``Error: <tool>:``."""


def new_session() -> dict:
    """Per-answer state. ``browser`` is the open page, its numbered elements, the values typed into page fields that
    are not a site's saved state (search boxes, quantities, option pickers), every URL shown and every press of a
    site's final button (placing an order, booking, submitting), kept even if a later click undoes its effect."""
    return {
        "citations": {},
        "pages_read": 0,
        "allowed_urls": [],
        "calls": 0,
        "trace": [],
        "browser": {"url": "", "elements": [], "fields": {}, "notice": "", "visited": [], "commits": []},
    }


def build_episode_world(initial: dict) -> dict:
    """A deep copy of a task's initial world with a fresh session, so no episode shares mutable state."""
    world = copy.deepcopy(initial)
    world["session"] = new_session()
    return world


def next_id(world: dict, prefix: str) -> str:
    counters = world.setdefault("id_counters", {})
    counters[prefix] = counters.get(prefix, 0) + 1
    return f"{prefix}-{counters[prefix]}"


def now(world: dict) -> datetime:
    return datetime.strptime(world["now"], MINUTE_FORMAT)


def parse_minute(value: str, field: str) -> str:
    """Normalizes ``YYYY-MM-DDTHH:MM`` (a space instead of ``T`` and trailing seconds are accepted)."""
    text = str(value).strip().replace(" ", "T")
    for fmt in (MINUTE_FORMAT, "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).strftime(MINUTE_FORMAT)
        except ValueError:
            continue
    raise ToolInputError(f"{field} must be a local date and time like 2026-03-12T14:00, got {value!r}")


def parse_day(value: str, field: str) -> str:
    """Normalizes ``YYYY-MM-DD``; a date and time keeps its date."""
    text = str(value).strip()
    try:
        return datetime.strptime(text[:10], DAY_FORMAT).strftime(DAY_FORMAT)
    except ValueError:
        raise ToolInputError(f"{field} must be a date like 2026-03-12, got {value!r}") from None


def long_date(day: date) -> str:
    """Mference's prompt date: ``Tuesday, 10 March 2026``."""
    return f"{day.strftime('%A')}, {day.day} {day.strftime('%B')} {day.year}"


def short_date(day: date) -> str:
    """Mference's abbreviated date: ``Mar 3, 2026``."""
    return f"{day.strftime('%b')} {day.day}, {day.year}"


def money(amount: float) -> str:
    return f"${amount:,.2f}"


def human_time(moment: datetime) -> str:
    """``2:30 PM``; prompts and oracle answers say times this way."""
    return moment.strftime("%I:%M %p").lstrip("0")


def day_offset(world: dict, days: int) -> date:
    return (now(world) + timedelta(days=days)).date()
