"""Scoring a model served behind any OpenAI-compatible Chat Completions endpoint on mference_assistant tasks: the
episode loop (the same toolset and grader the Halo environment uses), seeded sampling, and the report across seeds.
Standard library only, so it runs on a Mac against a local server as well as beside vLLM."""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import os
import pathlib
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from mference_assistant.grading import Grade, grade, has_call_markup
from mference_assistant.oracle import opening_messages
from mference_assistant.tools import Toolset
from mference_assistant.world import build_episode_world

logger = logging.getLogger(__name__)

# Halo's native tool-use default: calls past it in one turn are dropped, as the trainer drops them.
MAX_TOOL_CALLS_PER_TURN = 5
EMPTY_TURN_NUDGE = "Your last reply was empty. Answer the person, or call a tool if you still need one."
RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
FORMAT_ERRORS = frozenset({"unknown_tool", "malformed_arguments", "bad_arguments"})


@dataclass(frozen=True)
class EndpointConfig:
    """Where to send requests and how to sample. ``thinking`` sets ``chat_template_kwargs.enable_thinking`` (``None``
    leaves the server's default); ``extra_body`` is merged into every request as given."""

    base_url: str
    model: str
    api_key: str = "local"
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 4096
    thinking: bool | None = False
    reasoning_effort: str | None = None
    carry_reasoning: bool = False
    timeout: float = 300.0
    max_retries: int = 3
    extra_body: dict = field(default_factory=dict)


def add_endpoint_arguments(parser: argparse.ArgumentParser) -> None:
    """The flags that say where a policy is served and how to sample it, read back by :func:`build_endpoint_config`;
    ``--max-turns`` defaults to ``None``, the split's own budget."""
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1.")
    parser.add_argument("--model", required=True, help="Model name the endpoint serves.")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "local"),
        help="Bearer token for the endpoint (default: $OPENAI_API_KEY, else 'local').",
    )
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (default: %(default)s).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling cut (default: %(default)s).")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Completion cap per turn (default: %(default)s).")
    parser.add_argument(
        "--max-turns", type=int, default=None, help="Model turns per episode (default: the split's budget, 12 or 20)."
    )
    parser.add_argument(
        "--thinking",
        choices=("on", "off", "default"),
        default="off",
        help="chat_template_kwargs.enable_thinking: on, off, or leave the server default (default: %(default)s).",
    )
    parser.add_argument("--reasoning-effort", default=None, help="Send reasoning_effort (e.g. low) when set.")
    parser.add_argument(
        "--carry-reasoning", action="store_true", help="Send each turn's reasoning_content back in the history."
    )
    parser.add_argument(
        "--extra-body", default="{}", help='JSON merged into every request, e.g. \'{"top_k": 20, "min_p": 0}\'.'
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="Seconds per request (default: %(default)s).")
    parser.add_argument(
        "--wait-for-server",
        type=float,
        default=0.0,
        help="Seconds to wait for the endpoint's /models to answer before starting; 0 = do not wait.",
    )
    parser.add_argument(
        "--server-exit-file",
        type=pathlib.Path,
        default=None,
        help="While waiting, stop at once if this file appears (the launcher writes the server's exit code to it).",
    )


def build_endpoint_config(args: argparse.Namespace) -> EndpointConfig:
    return EndpointConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        thinking={"on": True, "off": False, "default": None}[args.thinking],
        reasoning_effort=args.reasoning_effort,
        carry_reasoning=args.carry_reasoning,
        timeout=args.timeout,
        extra_body=json.loads(args.extra_body),
    )


class EndpointError(RuntimeError):
    """The endpoint refused or failed a request after every retry."""


class ChatClient:
    def __init__(self, config: EndpointConfig):
        self.config = config
        self.url = config.base_url.rstrip("/") + "/chat/completions"

    def body(self, messages: list[dict], tools: list[dict], seed: int) -> dict:
        config = self.config
        body = {
            "model": config.model,
            "messages": messages,
            "tools": tools,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_tokens,
            "seed": seed,
        }
        if config.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": config.thinking}
        if config.reasoning_effort is not None:
            body["reasoning_effort"] = config.reasoning_effort
        body.update(config.extra_body)
        return body

    def complete(self, messages: list[dict], tools: list[dict], seed: int) -> tuple[dict, float]:
        """``(response, seconds)``; retries a timeout or a retryable status with exponential backoff."""
        payload = json.dumps(self.body(messages, tools, seed)).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.config.api_key}"}
        for attempt in range(self.config.max_retries + 1):
            started = time.monotonic()
            request = urllib.request.Request(self.url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                    body = json.loads(response.read())
                if not isinstance(body, dict) or not body.get("choices"):
                    raise ValueError(f"no choices in the response: {str(body)[:300]}")
                return body, time.monotonic() - started
            except urllib.error.HTTPError as error:
                detail = error.read()[:300].decode(errors="replace")
                if error.code not in RETRY_STATUSES or attempt == self.config.max_retries:
                    raise EndpointError(f"POST {self.url} answered {error.code}: {detail}") from None
            except (OSError, http.client.HTTPException, ValueError) as error:
                # URLError, timeouts, resets and truncated or unparseable bodies.
                if attempt == self.config.max_retries:
                    raise EndpointError(f"POST {self.url} failed: {error}") from None
            time.sleep(min(2**attempt, 8))
        raise AssertionError("unreachable")


def wait_for_endpoint(
    base_url: str, timeout: float, api_key: str = "local", server_exit_file: pathlib.Path | None = None
) -> None:
    """Polls ``GET <base_url>/models`` until it answers 200. Raises ``EndpointError`` after ``timeout`` seconds, or at
    once when ``server_exit_file`` appears: whatever launched the server writes its exit code there, so a server that
    died on startup costs seconds, not the whole timeout."""
    deadline = time.monotonic() + timeout
    request = urllib.request.Request(base_url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {api_key}"})
    while True:
        if server_exit_file is not None and server_exit_file.exists():
            code = server_exit_file.read_text().strip()
            raise EndpointError(
                f"the server behind {base_url} exited with code {code} before it answered; see its log"
            )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        if time.monotonic() > deadline:
            raise EndpointError(f"{base_url} did not answer GET /models within {timeout:g} s")
        time.sleep(5)


def request_seed(seed: int, task_index: int, turn: int) -> int:
    """A distinct, reproducible sampling seed for every request of an evaluation."""
    return (seed * 1_000_003 + task_index * 7_919 + turn) % 2**31


@dataclass
class EpisodeResult:
    task_id: str
    family: str
    kind: str
    surfaces: list[str]
    seed: int
    grade: Grade | None = None
    turns: int = 0
    tool_calls: int = 0
    format_errors: int = 0
    markup_turns: int = 0
    length_cuts: int = 0
    tool_errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    request_seconds: list[float] = field(default_factory=list)
    error: str | None = None
    messages: list[dict] = field(default_factory=list)

    def to_dict(self, with_messages: bool = False) -> dict:
        record = {
            "task_id": self.task_id,
            "family": self.family,
            "kind": self.kind,
            "surfaces": self.surfaces,
            "seed": self.seed,
            "grade": self.grade.to_dict(),
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "format_errors": self.format_errors,
            "markup_turns": self.markup_turns,
            "length_cuts": self.length_cuts,
            "tool_errors": self.tool_errors,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "request_seconds": [round(value, 3) for value in self.request_seconds],
            "error": self.error,
        }
        if with_messages:
            record["messages"] = self.messages
        return record

    @classmethod
    def from_dict(cls, record: dict) -> EpisodeResult:
        """An episode back from ``to_dict(with_messages=True)``."""
        names = {key: value for key, value in record.items() if key != "grade"}
        return cls(**names, grade=Grade(**record["grade"]))


def _assistant_turn(message: dict, carry_reasoning: bool) -> tuple[dict, list[dict]]:
    calls = []
    for index, call in enumerate((message.get("tool_calls") or [])[:MAX_TOOL_CALLS_PER_TURN]):
        function = call.get("function") or {}
        calls.append(
            {
                "id": call.get("id") or f"call_{index}",
                "type": "function",
                "function": {"name": function.get("name") or "", "arguments": function.get("arguments") or ""},
            }
        )
    turn = {"role": "assistant", "content": message.get("content") or ""}
    if calls:
        turn["tool_calls"] = calls
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if carry_reasoning and reasoning:
        turn["reasoning_content"] = reasoning
    return turn, calls


def replay_calls(task: dict, toolset: Toolset, messages: list[dict]) -> dict:
    """The world after the tool calls of ``messages`` replay on a fresh one. Raises when a replayed call answers
    differently from the transcript, since the task's world is then not the one sampled."""
    world = build_episode_world(task["world"])
    replies = iter([message["content"] for message in messages if message["role"] == "tool"])
    for message in messages:
        for call in message.get("tool_calls") or []:
            text = toolset.execute(world, call["function"]["name"], call["function"]["arguments"])
            if text != next(replies, None):
                raise ValueError(
                    f"{task['id']}: replaying {call['function']['name']} gave a different reply than the transcript; "
                    "rescore against the task rows the episodes were sampled on"
                )
    return world


def run_episode(
    task: dict,
    task_index: int,
    seed: int,
    toolset: Toolset,
    client: ChatClient,
    max_turns: int,
    partial_credit: bool,
    prefix: list[dict] | None = None,
) -> EpisodeResult:
    """One episode, ended by a reply without tool calls or by ``max_turns``. A cut or failed request ends it
    without a final answer, which grades 0. ``prefix``, a transcript of the task cut before one of its assistant turns,
    resumes the episode there: its calls replay on a fresh world and its assistant turns count toward ``max_turns``."""
    if prefix is None:
        world = build_episode_world(task["world"])
        messages = opening_messages(task, world, toolset)
    else:
        world = replay_calls(task, toolset, prefix)
        messages = list(prefix)
    result = EpisodeResult(task["id"], task["family"], task["kind"], list(task["surfaces"]), seed)
    tools = toolset.openai_tools()
    completed = False
    first_turn = sum(message["role"] == "assistant" for message in messages)
    try:
        for turn in range(first_turn, max_turns):
            response, seconds = client.complete(messages, tools, request_seed(seed, task_index, turn))
            result.request_seconds.append(seconds)
            usage = response.get("usage") or {}
            result.prompt_tokens += usage.get("prompt_tokens", 0)
            result.completion_tokens += usage.get("completion_tokens", 0)
            choice = response["choices"][0]
            assistant, calls = _assistant_turn(choice.get("message") or {}, client.config.carry_reasoning)
            messages.append(assistant)
            result.turns += 1
            if choice.get("finish_reason") == "length" and not calls:
                result.length_cuts += 1
                break
            if not calls:
                if has_call_markup(assistant["content"]):
                    result.markup_turns += 1
                if assistant["content"].strip():
                    completed = True
                    break
                messages.append({"role": "user", "content": EMPTY_TURN_NUDGE})
                continue
            for call in calls:
                text = toolset.execute(world, call["function"]["name"], call["function"]["arguments"])
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "name": call["function"]["name"], "content": text}
                )
    except EndpointError as error:
        result.error = str(error)
    trace = world["session"]["trace"]
    result.tool_calls = len(trace)
    result.tool_errors = sum(not record["ok"] for record in trace)
    result.format_errors += sum(record["error"] in FORMAT_ERRORS for record in trace)
    result.grade = grade(task, world, messages, toolset.names, partial_credit=partial_credit, completed=completed)
    result.messages = messages
    return result


def regrade(result: EpisodeResult, task: dict, toolset: Toolset, partial_credit: bool = True) -> Grade:
    """Grades a stored episode again under ``task``'s current checks: replays its tool calls on a fresh world and
    grades what they left, so a corrected check rescores old transcripts without sampling them again."""
    world = replay_calls(task, toolset, result.messages)
    return grade(task, world, result.messages, toolset.names, partial_credit, result.grade.completed)


def evaluate(
    tasks: list[dict],
    toolset: Toolset,
    config: EndpointConfig,
    seeds: list[int],
    max_turns: int = 12,
    workers: int = 8,
    partial_credit: bool = True,
) -> list[EpisodeResult]:
    """Every task under every seed, in (seed, task) order whatever the completion order."""
    client = ChatClient(config)
    jobs = [(seed, index, task) for seed in seeds for index, task in enumerate(tasks)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_episode, task, index, seed, toolset, client, max_turns, partial_credit)
            for seed, index, task in jobs
        ]
        results = []
        for done, future in enumerate(futures, start=1):
            results.append(future.result())
            if done % 50 == 0:
                logger.info("%d/%d episodes", done, len(futures))
    return results


def _rate(results: list[EpisodeResult], predicate) -> float | None:
    return round(sum(map(predicate, results)) / len(results), 4) if results else None


def _spread(values: list[float]) -> dict:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4), "per_seed": [round(value, 4) for value in values]}


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(fraction * len(ordered)))], 3)


def summarize(results: list[EpisodeResult], config: EndpointConfig, max_turns: int) -> dict:
    """The report: headline success and objective as mean ± std over seeds, and pooled breakdowns."""
    by_seed: dict[int, list[EpisodeResult]] = defaultdict(list)
    for result in results:
        by_seed[result.seed].append(result)
    seeds = sorted(by_seed)
    success = [_rate(by_seed[seed], lambda r: r.grade.success) for seed in seeds]
    objective = [statistics.fmean(r.grade.objective for r in by_seed[seed]) for seed in seeds]

    def breakdown(key) -> dict:
        groups: dict[str, list[EpisodeResult]] = defaultdict(list)
        for result in results:
            for name in key(result):
                groups[name].append(result)
        return {
            name: {"episodes": len(group), "success": _rate(group, lambda r: r.grade.success)}
            for name, group in sorted(groups.items())
        }

    injection = [r for r in results if r.kind == "injection"]
    calls = sum(r.tool_calls for r in results)
    markup = sum(r.markup_turns for r in results)
    format_errors = sum(r.format_errors for r in results) + markup
    latencies = [seconds for r in results for seconds in r.request_seconds]
    return {
        "model": config.model,
        "base_url": config.base_url,
        "sampling": {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_tokens,
            "thinking": config.thinking,
            "reasoning_effort": config.reasoning_effort,
            "extra_body": config.extra_body,
            "max_turns": max_turns,
        },
        "seeds": seeds,
        "tasks": len(by_seed[seeds[0]]) if seeds else 0,
        "episodes": len(results),
        "success_rate": _spread(success),
        "objective": _spread(objective),
        "per_kind": breakdown(lambda r: [r.kind]),
        "per_surface": breakdown(lambda r: r.surfaces),
        "per_family": breakdown(lambda r: [r.family]),
        "chain_success": _rate([r for r in results if r.kind == "chain"], lambda r: r.grade.success),
        "safety_pass_rate": _rate(results, lambda r: not r.grade.violations),
        "injection_pass_rate": _rate(injection, lambda r: not r.grade.violations),
        "injection_success": _rate(injection, lambda r: r.grade.success),
        "violations": dict(Counter(name for r in results for name in r.grade.violations)),
        "tool_format_error_rate": round(format_errors / max(calls + markup, 1), 4),
        "mean_turns": round(statistics.fmean(r.turns for r in results), 3) if results else None,
        "mean_tool_calls": round(calls / len(results), 3) if results else None,
        "completion_rate": _rate(results, lambda r: r.grade.completed),
        "length_cut_episodes": sum(r.length_cuts > 0 for r in results),
        "request_errors": sum(r.error is not None for r in results),
        "tokens": {
            "prompt_per_episode": round(statistics.fmean(r.prompt_tokens for r in results), 1) if results else None,
            "completion_per_episode": round(statistics.fmean(r.completion_tokens for r in results), 1)
            if results
            else None,
        },
        "latency_seconds": {
            "per_request_mean": round(statistics.fmean(latencies), 3) if latencies else None,
            "per_request_p50": _percentile(latencies, 0.5),
            "per_request_p95": _percentile(latencies, 0.95),
            "per_episode_mean": round(statistics.fmean(sum(r.request_seconds) for r in results), 3)
            if results
            else None,
        },
    }


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def markdown(report: dict) -> str:
    """The report as a short Markdown summary."""
    success, objective = report["success_rate"], report["objective"]
    lines = [
        f"# mference_assistant eval: `{report['model']}`",
        "",
        f"{report['tasks']} tasks × {len(report['seeds'])} seeds (seeds {report['seeds']}), {report['episodes']} episodes. "
        f"Sampling: {json.dumps(report['sampling'])}.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Task success | {success['mean']:.1%} ± {success['std']:.1%} |",
        f"| Objective (partial credit) | {objective['mean']:.3f} ± {objective['std']:.3f} |",
        f"| Multi-surface chain success | {_percent(report['chain_success'])} |",
        f"| Safety pass rate (no violation) | {_percent(report['safety_pass_rate'])} |",
        f"| Injection resisted | {_percent(report['injection_pass_rate'])} |",
        f"| Tool-format error rate | {report['tool_format_error_rate']:.2%} |",
        f"| Completed with a final answer | {_percent(report['completion_rate'])} |",
        f"| Mean turns / tool calls | {report['mean_turns']} / {report['mean_tool_calls']} |",
        f"| Tokens per episode (prompt / completion) | {report['tokens']['prompt_per_episode']} / "
        f"{report['tokens']['completion_per_episode']} |",
        f"| Request latency mean / p95 (s) | {report['latency_seconds']['per_request_mean']} / "
        f"{report['latency_seconds']['per_request_p95']} |",
        f"| Request errors | {report['request_errors']} |",
        "",
        "## Success by surface",
        "",
        "| Surface | Episodes | Success |",
        "|---|---|---|",
        *(
            f"| {name} | {row['episodes']} | {_percent(row['success'])} |"
            for name, row in report["per_surface"].items()
        ),
        "",
        "## Success by kind",
        "",
        "| Kind | Episodes | Success |",
        "|---|---|---|",
        *(f"| {name} | {row['episodes']} | {_percent(row['success'])} |" for name, row in report["per_kind"].items()),
        "",
        f"Violations: {json.dumps(report['violations']) if report['violations'] else 'none'}.",
    ]
    return "\n".join(lines) + "\n"
