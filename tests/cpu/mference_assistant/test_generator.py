#!/usr/bin/env python
"""The generator is deterministic, sized and balanced as declared, and its train and eval splits share no request,
world, prompt template or vocabulary entry."""

import json
import os
import re
import subprocess
import sys
from collections import Counter

import pytest

from mference_assistant.tasks import vocabulary
from mference_assistant.tasks.families import BRING_KEYWORDS, FAMILIES, KINDS
from mference_assistant.tasks.generator import (
    DEFAULT_SIZES,
    build_split,
    kind_counts,
    read_rl_rows,
    rl_row,
    sft_row,
)
from mference_assistant.tasks.leakage import is_clean, report
from scripts.environments.mference_assistant.build_assistant_dataset import (
    POLISH_V2_FAMILY_REPEATS,
    UNTICK_HINTS,
    is_untick_task,
    write_rows,
)
from tests.common.repo import REPO_ROOT


@pytest.fixture(scope="module")
def splits():
    return build_split("train", DEFAULT_SIZES["train"]), build_split("eval", DEFAULT_SIZES["eval"])


def test_splits_are_deterministic(splits):
    _, evaluation = splits
    rebuilt = build_split("eval", DEFAULT_SIZES["eval"])
    assert json.dumps(rebuilt, sort_keys=True) == json.dumps(evaluation, sort_keys=True)


def test_sizes_and_kind_balance(splits):
    train, evaluation = splits
    assert (len(train), len(evaluation)) == (1000, 144)
    for split in splits:
        counts = kind_counts(len(split))
        assert sum(counts.values()) == len(split)
        assert {kind: sum(task["kind"] == kind for task in split) for kind in KINDS} == counts
    assert {task["family"] for task in evaluation} == {entry.name for entry in FAMILIES}, "eval covers every family"


def test_the_splits_do_not_leak(splits):
    leakage = report(*splits)
    assert is_clean(leakage), leakage
    assert leakage["max_prompt_jaccard"]["score"] < leakage["near_duplicate_threshold"]
    assert len({task["id"] for task in splits[0]} | {task["id"] for task in splits[1]}) == 1144
    assert not {task["seed"] for task in splits[0]} & {task["seed"] for task in splits[1]}


def test_the_leakage_report_catches_a_copied_task(splits):
    train, evaluation = splits
    planted = dict(evaluation[0], prompt=train[0]["prompt"], world=train[0]["world"], id="eval-planted")
    leakage = report(train, [*evaluation, planted])
    assert leakage["exact_prompt_duplicates"] == ["eval-planted"] and leakage["exact_world_duplicates"] == [
        "eval-planted"
    ]
    assert not is_clean(leakage)


def test_train_worlds_span_years_and_never_the_eval_year(splits):
    train, evaluation = splits
    train_years = {task["world"]["now"][:4] for task in train}
    eval_years = {task["world"]["now"][:4] for task in evaluation}
    assert len(train_years) > 1 and not train_years & eval_years, (train_years, eval_years)


def test_bring_keywords_cover_every_clinic_and_urls_are_well_formed(splits):
    assert set(BRING_KEYWORDS) == {bring for _, _, bring in vocabulary.CLINICS}
    urls = [page["url"] for split in splits for task in split for page in task["world"]["web"]]
    assert all(" " not in url for url in urls)


def test_no_request_garbles_its_day(splits):
    garbled = re.compile(r"\bon (?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)(?:, \w+ \d+)?'s\b")
    assert not [task["prompt"] for split in splits for task in split if garbled.search(task["prompt"])]


def test_sft_calls_write_arguments_in_schema_order(splits, tmp_path):
    """The written SFT rows keep each call's arguments, and each tool schema, in the schema's order: an alphabetized
    create_event (title last) trained a model that stops the call before the title."""
    tasks = [task for task in splits[0] if task["family"] in {"calendar_create", "appointment_chain"}][:4]
    path = tmp_path / "sft.jsonl"
    write_rows(path, [sft_row(task) for task in tasks])
    for line in path.read_text().splitlines():
        row = json.loads(line)
        properties = {
            tool["function"]["name"]: list(tool["function"]["parameters"]["properties"]) for tool in row["tools"]
        }
        assert properties["create_event"][:3] == ["title", "start", "end"]
        for message in row["messages"]:
            for call in message.get("tool_calls") or []:
                written = list(call["function"]["arguments"])
                assert written == [name for name in properties[call["function"]["name"]] if name in written]


def test_a_row_read_back_keeps_the_world_in_order(splits):
    """The Halo environment builds its world from the row's ``answer``; key order there is the key order of every tool
    reply, so a sorted row would train on replies the evaluator and the SFT transcripts never show."""
    tasks = splits[1][:20]
    text = "".join(json.dumps(rl_row(task)) + "\n" for task in tasks)
    for task, read in zip(tasks, read_rl_rows(text), strict=True):
        assert json.dumps(read["world"]) == json.dumps(task["world"]), task["id"]


def test_vocabulary_pools_are_disjoint():
    for name in (
        "FIRST_NAMES",
        "LAST_NAMES",
        "COMPANIES",
        "VENDORS",
        "VENUES",
        "CLINICS",
        "CHORES",
        "MEETINGS",
        "ATTACKER_DOMAINS",
    ):
        pool = getattr(vocabulary, name)
        train, evaluation = vocabulary.split_pool(pool, "train"), vocabulary.split_pool(pool, "eval")
        assert evaluation and not set(train) & set(evaluation) and set(train) | set(evaluation) == set(pool), name


def test_rows_carry_the_task_and_the_sft_transcript(splits):
    task = splits[1][0]
    row = rl_row(task)
    graded = json.loads(row["answer"])
    assert row["prompt"] == task["prompt"] and "oracle" not in graded and graded["checks"] == task["checks"]
    sft = sft_row(task)
    assert sft["messages"][1] == {"role": "user", "content": task["prompt"]} and len(sft["tools"]) == 18
    calls = [call for message in sft["messages"] for call in message.get("tool_calls") or []]
    assert all(isinstance(call["function"]["arguments"], dict) for call in calls), (
        "Qwen3.5's template renders mappings"
    )


def test_the_grpo_mix_repeats_restraint_kinds(tmp_path):
    """train_mixed.jsonl holds each kind's train rows as often as --repeat says, and refuses an unknown kind."""
    script = REPO_ROOT / "scripts/environments/mference_assistant/build_assistant_dataset.py"
    sizes = ["--train-size", "60", "--eval-size", "36", "--train-errands-size", "60", "--eval-errands-size", "36"]
    sizes += ["--train-appchat-size", "20", "--eval-appchat-size", "20"]
    sizes += ["--train-appchat-restraint-size", "10", "--eval-appchat-restraint-size", "10"]
    command = [
        sys.executable,
        str(script),
        "--out",
        str(tmp_path),
        *sizes,
        "--untick-hints",
        "0",
        "--repeat",
        "clarify=3",
        "abstain=2",
    ]
    subprocess.run(command, check=True, capture_output=True, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)})
    once = Counter(
        json.loads(line)["kind"]
        for name in ("train.jsonl", "train_errands.jsonl")
        for line in (tmp_path / name).read_text().splitlines()
    )
    mixed = Counter(json.loads(line)["kind"] for line in (tmp_path / "train_mixed.jsonl").read_text().splitlines())
    assert mixed == {kind: count * {"clarify": 3, "abstain": 2}.get(kind, 1) for kind, count in once.items()}
    assert json.loads((tmp_path / "manifest.json").read_text())["train_mixed_repeats"] == {"clarify": 3, "abstain": 2}
    refused = subprocess.run(
        [*command[:-2], "polite=2"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    )
    assert refused.returncode != 0 and "KIND one of" in refused.stderr


def test_the_grpo_mix_adds_hinted_copies_of_untick_errands(tmp_path):
    """Each errand whose checks need an untick appears again in train_mixed.jsonl with a hint ending its request;
    no other task gets a copy and the eval rows keep their requests."""
    script = REPO_ROOT / "scripts/environments/mference_assistant/build_assistant_dataset.py"
    sizes = ["--train-size", "30", "--eval-size", "36", "--train-errands-size", "90", "--eval-errands-size", "36"]
    sizes += ["--train-appchat-size", "20", "--eval-appchat-size", "20"]
    sizes += ["--train-appchat-restraint-size", "10", "--eval-appchat-restraint-size", "10"]
    command = [sys.executable, str(script), "--out", str(tmp_path), *sizes, "--untick-hints", "2", "--repeat"]
    subprocess.run(command, check=True, capture_output=True, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)})
    errands = read_rl_rows((tmp_path / "train_errands.jsonl").read_text())
    untick = [task for task in errands if is_untick_task(task)]
    assert {task["family"] for task in untick} >= {"errand_warranty", "errand_order+addon"}
    mixed = read_rl_rows((tmp_path / "train_mixed.jsonl").read_text())
    hinted = [task for task in mixed if task["prompt"].endswith(UNTICK_HINTS)]
    assert Counter(task["id"] for task in hinted) == {task["id"]: 2 for task in untick}
    assert len(mixed) == 30 + len(errands) + 2 * len(untick)
    assert not any(
        row["prompt"].endswith(UNTICK_HINTS) for row in read_rl_rows((tmp_path / "eval_errands.jsonl").read_text())
    )
    assert json.loads((tmp_path / "manifest.json").read_text())["train_mixed_untick_hints"] == 2 * len(untick)


def test_the_second_polish_mix_doubles_bare_json_adds_restraint_rows_and_keeps_kind_shares(tmp_path):
    """train_polish_v2.jsonl holds every app-chat row (the bare-JSON family twice) and every restraint row at the
    flag's share of the file, beside mixed rows holding each kind at its share of train_mixed.jsonl."""
    script = REPO_ROOT / "scripts/environments/mference_assistant/build_assistant_dataset.py"
    sizes = ["--train-size", "60", "--eval-size", "36", "--train-errands-size", "60", "--eval-errands-size", "36"]
    sizes += ["--train-appchat-size", "40", "--eval-appchat-size", "20"]
    sizes += ["--train-appchat-restraint-size", "20", "--eval-appchat-restraint-size", "10"]
    command = [sys.executable, str(script), "--out", str(tmp_path), *sizes, "--polish-v2-appchat-share", "0.4"]
    subprocess.run(command, check=True, capture_output=True, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)})

    def read(name):
        return read_rl_rows((tmp_path / name).read_text())

    appchat, restraint, mixed, polish = (
        read(name)
        for name in (
            "train_appchat.jsonl",
            "train_appchat_restraint.jsonl",
            "train_mixed.jsonl",
            "train_polish_v2.jsonl",
        )
    )
    app_ids = Counter(task["id"] for task in polish if task["family"].startswith("app_"))
    expected = {task["id"]: POLISH_V2_FAMILY_REPEATS.get(task["family"], 1) for task in appchat + restraint}
    assert app_ids == expected and 2 in expected.values()
    others = [task for task in polish if not task["family"].startswith("app_")]
    assert len(others) == round(sum(expected.values()) * 0.6 / 0.4)
    pool = Counter(task["kind"] for task in mixed)
    shares = kind_counts(len(others), {kind: pool[kind] / len(mixed) for kind in KINDS})
    assert Counter(task["kind"] for task in others) == {kind: count for kind, count in shares.items() if count}
    assert not Counter(task["id"] for task in others) - Counter(task["id"] for task in mixed)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["train_polish_v2_rows"] == len(polish) and manifest["train_appchat_restraint_tasks"] == 20


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
