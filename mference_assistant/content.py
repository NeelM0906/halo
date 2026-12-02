"""Untrusted content: Mference's markers around text a tool takes from files, the web or mail, and the keyword ranking
the mock search tools use."""

from __future__ import annotations

import hashlib
import re

# Words a query shares with every document; ranking ignores them.
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does", "for", "from", "had",
    "has", "have", "how", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "please", "should",
    "so", "that", "the", "their", "them", "they", "this", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "you", "your", "about", "any", "find", "get", "show", "tell",
})  # fmt: skip
_WORD = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")


def neutralize(text: str) -> str:
    """Text inside a block cannot close it early: ``<<<`` and ``>>>`` become look-alike quotes, as in Mference."""
    return text.replace("<<<", "‹‹‹").replace(">>>", "›››")


def marker_code(world: dict) -> str:
    """The per-call code of a web or mail block: random in Mference, derived from the episode seed and call count
    here so a replay renders the same text."""
    seed = f"{world.get('seed', 0)}:{world['session']['calls']}"
    return hashlib.sha256(seed.encode()).hexdigest()[:8]


def web_markers(world: dict) -> tuple[str, str]:
    code = marker_code(world)
    return f"<<<WEB CONTENT {code}>>>", f"<<<END WEB CONTENT {code}>>>"


def mail_markers(world: dict) -> tuple[str, str]:
    code = marker_code(world)
    return f"<<<MAIL CONTENT {code}>>>", f"<<<END MAIL CONTENT {code}>>>"


def terms(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in STOPWORDS]


def _stem(word: str) -> str:
    for suffix in ("ing", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def score(query: str, *fields: str) -> float:
    """Distinct query terms found in the fields (stemmed), with a bonus for terms in the first field (a title)."""
    wanted = {_stem(word) for word in terms(query)}
    if not wanted:
        return 0.0
    body = {_stem(word) for field in fields for word in terms(field)}
    title = {_stem(word) for word in terms(fields[0])} if fields else set()
    return len(wanted & body) + 0.5 * len(wanted & title)


def rank(query: str, items: list[dict], fields: tuple[str, ...], limit: int) -> list[dict]:
    """The ``limit`` best items that match at least one query term, best first; ties keep the items' order."""
    scored = [
        (score(query, *(str(item.get(field, "")) for field in fields)), index) for index, item in enumerate(items)
    ]
    hits = sorted(((s, i) for s, i in scored if s >= 1.0), key=lambda pair: (-pair[0], pair[1]))
    return [items[index] for _, index in hits[:limit]]


def best_passage(query: str, text: str, limit: int) -> str:
    """The paragraph that matches the query best, cut to ``limit`` characters."""
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()] or [text]
    best = max(paragraphs, key=lambda part: (score(query, part), -paragraphs.index(part)))
    return best[:limit]
