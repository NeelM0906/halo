"""Source numbers for one answer: files and web pages share one sequence, and a source keeps its first number."""

from __future__ import annotations


def cite(world: dict, key: str) -> int:
    """The number of source ``key`` (``file:<path>`` or ``web:<url>``), assigned on first sight."""
    numbers = world["session"]["citations"]
    if key not in numbers:
        numbers[key] = len(numbers) + 1
    return numbers[key]


def file_key(path: str) -> str:
    return f"file:{path}"


def web_key(url: str) -> str:
    return f"web:{url.rstrip('/')}"
