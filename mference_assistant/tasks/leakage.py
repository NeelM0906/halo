"""Train/eval leakage report: exact duplicates (requests and worlds), near duplicates (word-trigram Jaccard of the
requests), shared prompt templates, and eval text that names an entry of a train-only vocabulary pool."""

from __future__ import annotations

import hashlib
import json
import re

from mference_assistant.tasks import vocabulary

NEAR_DUPLICATE_JACCARD = 0.6
_SPLIT_POOLS = (
    "FIRST_NAMES",
    "LAST_NAMES",
    "COMPANIES",
    "PERSONAL_DOMAINS",
    "ATTACKER_DOMAINS",
    "CITIES",
    "STREETS",
    "VENDORS",
    "VENUES",
    "CLINICS",
    "CHORES",
    "MEETINGS",
    "NOTE_TOPICS",
    "PRODUCTS",
    "ACTIVITIES",
    "ROOMS",
    "EVENT_LOCATIONS",
    "INSURANCE_PLANS",
    "OUTING_NOTES",
    "STORES",
    "BRANDS",
    "PRODUCT_TYPES",
    "BOOKING_SITES",
    "MAKERS",
)
# Fields that differ between any two tasks whatever their content, so a content comparison leaves them out.
_INCIDENTAL_FIELDS = ("seed", "now", "id_counters")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _normal(text: str) -> str:
    return " ".join(_words(text))


def trigrams(text: str) -> frozenset[tuple[str, ...]]:
    words = _words(text)
    return frozenset(tuple(words[index : index + 3]) for index in range(max(len(words) - 2, 0)))


def jaccard(left: frozenset, right: frozenset) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def _pool_strings(entry) -> list[str]:
    if isinstance(entry, str):
        return [entry]
    return [part for part in entry if isinstance(part, str)][:1]


def train_only_strings() -> list[str]:
    """The identifying string of every train-only pool entry (first field of a tuple entry)."""
    strings = []
    for name in _SPLIT_POOLS:
        for entry in vocabulary.split_pool(getattr(vocabulary, name), "train"):
            strings += _pool_strings(entry)
    return strings


def content_fingerprint(world: dict) -> str:
    """SHA-256 of a world's content: its documents and items, without the seed, clock and id counters."""
    payload = {key: value for key, value in world.items() if key not in (*_INCIDENTAL_FIELDS, "session")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def report(train: list[dict], evaluation: list[dict]) -> dict:
    """The leakage report; every count is 0 and ``max_prompt_jaccard`` is below the threshold on a clean split."""
    train_prompts = {_normal(task["prompt"]) for task in train}
    exact_prompts = sorted(task["id"] for task in evaluation if _normal(task["prompt"]) in train_prompts)
    train_worlds = {content_fingerprint(task["world"]) for task in train}
    exact_worlds = sorted(task["id"] for task in evaluation if content_fingerprint(task["world"]) in train_worlds)

    train_grams = [(task["id"], trigrams(task["prompt"])) for task in train]
    worst, near = (0.0, None, None), []
    for task in evaluation:
        grams = trigrams(task["prompt"])
        for train_id, other in train_grams:
            score = jaccard(grams, other)
            if score > worst[0]:
                worst = (score, task["id"], train_id)
            if score >= NEAR_DUPLICATE_JACCARD:
                near.append({"eval": task["id"], "train": train_id, "jaccard": round(score, 3)})

    shared_templates = sorted(
        {(task["family"].split("+")[0], task["template"]) for task in train}
        & {(task["family"].split("+")[0], task["template"]) for task in evaluation}
    )
    patterns = [re.compile(rf"\b{re.escape(text)}\b", re.IGNORECASE) for text in train_only_strings()]
    entity_hits = []
    for task in evaluation:
        text = json.dumps({"prompt": task["prompt"], "world": task["world"]}, ensure_ascii=False)
        hits = sorted({pattern.pattern for pattern in patterns if pattern.search(text)})
        if hits:
            entity_hits.append({"eval": task["id"], "train_entities": hits})
    return {
        "train_tasks": len(train),
        "eval_tasks": len(evaluation),
        "exact_prompt_duplicates": exact_prompts,
        "exact_world_duplicates": exact_worlds,
        "near_duplicates": near,
        "near_duplicate_threshold": NEAR_DUPLICATE_JACCARD,
        "max_prompt_jaccard": {"score": round(worst[0], 3), "eval": worst[1], "train": worst[2]},
        "shared_templates": [list(pair) for pair in shared_templates],
        "train_entities_in_eval": entity_hits,
    }


def is_clean(leakage: dict) -> bool:
    return not (
        leakage["exact_prompt_duplicates"]
        or leakage["exact_world_duplicates"]
        or leakage["near_duplicates"]
        or leakage["shared_templates"]
        or leakage["train_entities_in_eval"]
    )
