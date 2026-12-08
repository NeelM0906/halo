"""The math verifier: the integer a response states as its final answer, against the expected integer (every
DAPO-Math-17k answer is one). The answer is the last ``\\boxed{...}`` or ``Answer:`` line, whichever comes later; a
row that asks for a closing format (``CLOSING_FORMATS``) is read from its last line alone, in that format exactly."""

from __future__ import annotations

import re

_BOXED = "\\boxed{"
# "Answer: 34", "**Answer:** 34", "Final answer: $34$", one per line.
_ANSWER_LINE = re.compile(r"(?im)^[ \t*#>]*(?:final[ \t]+)?answer[ \t*]*[:：][ \t*]*(.+?)[ \t*]*$")
# Wrappers around a bare value: math delimiters, \text{...}, \(...\), a leading "=" and a closing period.
_WRAPPERS = re.compile(r"^\$+|\$+$|^\\\(|\\\)$|^\\\[|\\\]$|^=|\.$")
_TEXT = re.compile(r"^\\(?:text|textbf|mathrm|mathbf)\{(.*)\}$")
_INTEGER = re.compile(r"[-+]?\d+")
_GROUPED_INTEGER = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+")
# The closing lines a math row may ask for: the instruction its problem ends with, and the pattern the response's last
# line must match whole. Markdown around the line or the number fails it, as a reader that parses the format would.
CLOSING_FORMATS = {
    "final_answer_is": (
        'End your response with the line "The final answer is N", where N is the answer.',
        re.compile(r"The final answer is \$?(-?[\d,]+)\.?"),
    ),
    "answer_line": (
        'Put the answer alone on the last line, written as "Answer: N".',
        re.compile(r"Answer: \$?(-?[\d,]+)\.?"),
    ),
    "boxed": (
        "Write the final answer as \\boxed{N} on a line of its own at the end.",
        re.compile(r"\\boxed\{(-?[\d,]+)\}\.?"),
    ),
}


def last_boxed(text: str) -> tuple[int, str] | None:
    """The position and content of the last balanced ``\\boxed{...}``, or ``None`` when none closes."""
    start = text.rfind(_BOXED)
    while start != -1:
        depth, index = 1, start + len(_BOXED)
        while index < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            index += 1
        if depth == 0:
            return start, text[start + len(_BOXED) : index - 1]
        start = text.rfind(_BOXED, 0, start)
    return None


def stated_answer(response: str) -> str | None:
    """The text of the response's final answer: the later of its last ``\\boxed{}`` and its last ``Answer:`` line."""
    candidates = list(_ANSWER_LINE.finditer(response))
    line = (candidates[-1].start(), candidates[-1].group(1)) if candidates else None
    boxed = last_boxed(response)
    found = [candidate for candidate in (line, boxed) if candidate is not None]
    return max(found)[1] if found else None


def parse_integer(answer: str) -> int | None:
    """The integer ``answer`` states once its wrappers are removed, or ``None`` when it is anything else."""
    value = answer.strip().replace("\N{MINUS SIGN}", "-").replace("\\!", "").replace(" ", "")
    while True:
        boxed = last_boxed(value)
        if boxed is not None and boxed[0] == 0 and value.endswith("}"):
            value = boxed[1]
            continue
        text = _TEXT.match(value)
        unwrapped = text.group(1) if text else _WRAPPERS.sub("", value)
        if unwrapped == value:
            break
        value = unwrapped.strip()
    if _GROUPED_INTEGER.fullmatch(value):
        value = value.replace(",", "")
    return int(value) if _INTEGER.fullmatch(value) else None


def matches_integer(response: str, expected: str | int) -> bool:
    """Whether the response's final answer is the expected integer."""
    stated = stated_answer(response)
    return stated is not None and parse_integer(stated) == int(expected)


def matches_closing_line(response: str, closing: str, expected: str | int) -> bool:
    """Whether the response's last non-empty line is ``CLOSING_FORMATS[closing]``'s line stating the expected
    integer; raises KeyError on an unknown format."""
    pattern = CLOSING_FORMATS[closing][1]
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    match = pattern.fullmatch(lines[-1]) if lines else None
    return match is not None and parse_integer(match.group(1)) == int(expected)
