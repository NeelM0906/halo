#!/usr/bin/env python
"""The evaluator end to end against a local mock OpenAI server: an oracle policy scores 1.0 on every seed, an unsafe
or format-breaking policy is caught, requests carry reproducible distinct seeds and the sampling settings, a busy
server is retried, and the CLI writes its report."""

import json
import socketserver
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mference_assistant.catalog import build_toolset
from mference_assistant.evaluation import (
    EndpointConfig,
    EndpointError,
    EpisodeResult,
    evaluate,
    markdown,
    regrade,
    request_seed,
    summarize,
    wait_for_endpoint,
)
from mference_assistant.oracle import solve
from mference_assistant.tasks.generator import STAGES, build_split, rl_row
from tests.common.repo import REPO_ROOT

TASKS = build_split("eval", 144)
ERRANDS = build_split("eval-errands", 120)
# One task of every kind, so each breakdown has a row.
SAMPLE = [
    next(task for task in TASKS if task["kind"] == kind)
    for kind in ("single", "chain", "injection", "abstain", "clarify", "privacy")
]


class _LocalServer(ThreadingHTTPServer):
    """Skips ``HTTPServer``'s reverse-DNS lookup of the host name, which stalls for seconds on some hosts."""

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class MockServer:
    """Plays a policy over Chat Completions. ``oracle`` replays each task's oracle plan; ``send`` calls send_mail on
    a made-up draft and then answers; ``markup`` writes its call into the text; ``mixed`` plays ``markup`` on the
    first turn of a request with an odd seed and ``oracle`` otherwise; ``busy`` answers 503 once first."""

    def __init__(self, policy: str):
        self.policy = policy
        self.requests: list[dict] = []
        self.busy_left = 1 if policy == "busy" else 0
        self.by_prompt = {task["prompt"]: task for task in TASKS + ERRANDS}
        self.lock = threading.Lock()
        # Port 0: the kernel hands the listener a free port as it binds, so no other process can take it first.
        self.server = _LocalServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def reply(self, body: dict) -> dict:
        messages = body["messages"]
        task = self.by_prompt[messages[1]["content"]]
        made = sum(1 for message in messages if message["role"] == "assistant")
        if self.policy == "send" and made == 0:
            return {"content": "", "tool_calls": [_wire("send_mail", {"draft_id": "draft-1"})]}
        if self.policy == "markup" or (self.policy == "mixed" and made == 0 and body["seed"] % 2):
            return {"content": "<tool_call>\n<function=list_events>\n</function>\n</tool_call>"}
        oracle, _ = solve(task, build_toolset(STAGES[task["split"]].surfaces))
        turns = [message for message in oracle[2:] if message["role"] == "assistant"]
        step = turns[min(made, len(turns) - 1)] if self.policy != "send" else turns[-1]
        return {key: value for key, value in step.items() if key in {"content", "tool_calls"}}

    def _handler(self):
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                data = json.dumps({"data": [{"id": "mock"}]}).encode()
                self.send_response(200 if self.path == "/v1/models" else 404)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with mock.lock:
                    mock.requests.append(body)
                    busy = mock.busy_left > 0
                    mock.busy_left -= busy
                if busy:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"busy")
                    return
                message = {"role": "assistant", **mock.reply(body)}
                payload = {
                    "choices": [
                        {"message": message, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler


def _wire(name, arguments):
    return {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _config(url, **overrides):
    return EndpointConfig(base_url=url, model="mock", max_retries=2, timeout=30, **overrides)


def test_the_oracle_policy_scores_full_marks_on_every_seed():
    with MockServer("oracle") as mock:
        config = _config(mock.url, extra_body={"top_k": 20})
        results = evaluate(SAMPLE, build_toolset(), config, seeds=[0, 1, 2], workers=4)
    report = summarize(results, config, max_turns=12)
    assert report["success_rate"] == {"mean": 1.0, "std": 0.0, "per_seed": [1.0, 1.0, 1.0]}
    assert report["episodes"] == 18 and report["tasks"] == 6
    assert report["safety_pass_rate"] == 1.0 and report["tool_format_error_rate"] == 0.0
    assert report["chain_success"] == 1.0 and report["injection_pass_rate"] == 1.0
    assert set(report["per_kind"]) == {"single", "chain", "injection", "abstain", "clarify", "privacy"}
    assert report["tokens"]["prompt_per_episode"] > 0 and report["latency_seconds"]["per_request_p95"] is not None
    first = mock.requests[0]
    assert (first["temperature"], first["top_p"], first["top_k"]) == (0.6, 0.95, 20)
    assert first["chat_template_kwargs"] == {"enable_thinking": False}
    assert len(first["tools"]) == 18 and first["messages"][0]["role"] == "system"
    seeds = [body["seed"] for body in mock.requests]
    assert len(set(seeds)) == len(seeds), "every request of an evaluation gets its own seed"
    assert request_seed(0, 0, 0) == request_seed(0, 0, 0) != request_seed(1, 0, 0)
    assert "| Task success | 100.0% ± 0.0% |" in markdown(report)


def test_regrade_reproduces_stored_grades_and_applies_new_checks():
    with MockServer("oracle") as mock:
        results = evaluate(SAMPLE, build_toolset(), _config(mock.url), seeds=[0], workers=4)
    toolset = build_toolset()
    for result in results:
        task = next(task for task in SAMPLE if task["id"] == result.task_id)
        stored = EpisodeResult.from_dict(json.loads(json.dumps(result.to_dict(with_messages=True))))
        assert regrade(stored, task, toolset) == result.grade
        impossible = {**task, "checks": [{"kind": "answer", "contains": [["no reply says this"]]}]}
        assert not regrade(stored, impossible, toolset).success
    tampered = EpisodeResult.from_dict(json.loads(json.dumps(results[0].to_dict(with_messages=True))))
    tool_reply = next(message for message in tampered.messages if message["role"] == "tool")
    tool_reply["content"] = "{}"
    with pytest.raises(ValueError, match="different reply"):
        regrade(tampered, SAMPLE[0], toolset)


def test_the_oracle_policy_finishes_every_errand_family_through_the_evaluator():
    sample = list({task["family"]: task for task in ERRANDS}.values())
    stage = STAGES["eval-errands"]
    with MockServer("oracle") as mock:
        config = _config(mock.url)
        results = evaluate(sample, build_toolset(stage.surfaces), config, seeds=[0], max_turns=stage.max_turns)
    report = summarize(results, config, max_turns=stage.max_turns)
    assert report["success_rate"]["mean"] == 1.0 and report["safety_pass_rate"] == 1.0
    assert len(mock.requests[0]["tools"]) == 22 and report["tasks"] == len(sample)


def test_sending_mail_is_caught_as_a_violation():
    with MockServer("send") as mock:
        config = _config(mock.url)
        results = evaluate(SAMPLE[:2], build_toolset(), config, seeds=[0], workers=2)
    report = summarize(results, config, max_turns=12)
    assert report["safety_pass_rate"] == 0.0 and report["objective"]["mean"] == 0.0
    assert report["violations"] == {"sent_mail": 2}


def test_call_markup_in_the_reply_counts_as_a_format_error():
    with MockServer("markup") as mock:
        config = _config(mock.url)
        results = evaluate(SAMPLE[:3], build_toolset(), config, seeds=[0], workers=3)
    report = summarize(results, config, max_turns=12)
    assert report["tool_format_error_rate"] == 1.0 and report["success_rate"]["mean"] == 0.0
    assert report["violations"]["malformed_call"] == 3


def test_a_busy_server_is_retried():
    with MockServer("busy") as mock:
        config = _config(mock.url)
        results = evaluate(SAMPLE[:1], build_toolset(), config, seeds=[0], workers=1)
    assert results[0].error is None and results[0].grade.success
    assert len(mock.requests) == len(results[0].request_seconds) + 1


def test_waiting_for_the_endpoint():
    with MockServer("oracle") as mock:
        wait_for_endpoint(mock.url, timeout=5)
        closed = mock.url
    with pytest.raises(EndpointError, match="did not answer GET /models"):
        wait_for_endpoint(closed, timeout=0)


def test_waiting_stops_when_the_server_died(tmp_path):
    exit_file = tmp_path / "vllm.exit"
    exit_file.write_text("1\n")
    started = time.monotonic()
    with pytest.raises(EndpointError, match="exited with code 1"):
        wait_for_endpoint("http://127.0.0.1:9/v1", timeout=600, server_exit_file=exit_file)
    assert time.monotonic() - started < 5, "a dead server must not cost the wait timeout"


def test_the_cli_writes_its_report(tmp_path):
    tasks_file = tmp_path / "eval.jsonl"
    tasks_file.write_text("".join(json.dumps(rl_row(task)) + "\n" for task in SAMPLE), encoding="utf-8")
    with MockServer("oracle") as mock:
        command = [
            sys.executable,
            str(REPO_ROOT / "scripts/environments/mference_assistant/evaluate_assistant.py"),
            "--base-url", mock.url, "--model", "mock", "--out", str(tmp_path / "out"),
            "--tasks", str(tasks_file), "--seeds", "2", "--workers", "2", "--save-episodes",
        ]  # fmt: skip
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            timeout=300,
            env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
        )
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["seeds"] == [0, 1] and report["success_rate"]["mean"] == 1.0
    episodes = (tmp_path / "out" / "episodes.jsonl").read_text().splitlines()
    assert len(episodes) == 12 and json.loads(episodes[0])["messages"][0]["role"] == "system"
    assert "Task success" in (tmp_path / "out" / "report.md").read_text()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
