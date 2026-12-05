#!/usr/bin/env python
"""The rollout server hold: a release stops the held server and ends the hold with 0, a server that dies ends it with
the server's code, and the GRPO trainer's exit trap releases its vLLM job's hold whatever status the trainer ends with."""

import socket
import subprocess
import sys
import time

import pytest

from scripts.environments.mference_assistant import hold_server
from scripts.environments.mference_assistant import launch_assistant_jobs as launch
from tests.common.ports import free_port
from tests.common.repo import REPO_ROOT

HOLD = str(REPO_ROOT / "scripts/environments/mference_assistant/hold_server.py")
SERVER = [sys.executable, "-c", "import time; time.sleep(600)"]


def _start_hold(port: int, command: list[str]) -> subprocess.Popen:
    """A hold process, returned once its release port accepts connections (a bare connect releases nothing)."""
    held = subprocess.Popen([sys.executable, HOLD, "hold", "--port", str(port), "--", *command])
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and held.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return held
        except OSError:
            time.sleep(0.1)
    held.kill()
    raise AssertionError(f"the hold never listened on port {port}")


def test_a_release_stops_the_held_server_and_ends_the_hold_with_zero():
    port = free_port()
    held = _start_hold(port, SERVER)
    assert held.poll() is None, "the hold ended before any release"
    assert hold_server.release(f"http://127.0.0.1:{port}", attempts=3, retry_after=0.5)
    assert held.wait(30) == 0


def test_a_server_that_dies_ends_the_hold_with_its_code():
    port = free_port()
    held = _start_hold(port, [sys.executable, "-c", "import time; time.sleep(1); raise SystemExit(3)"])
    assert held.wait(30) == 3


def test_release_reports_a_hold_nobody_answers():
    assert not hold_server.release(f"http://127.0.0.1:{free_port()}", attempts=2, retry_after=0)


@pytest.mark.parametrize("status", [0, 3])
def test_the_trainer_exit_trap_releases_the_hold_and_keeps_the_trainer_status(status):
    port = free_port()
    held = _start_hold(port, SERVER)
    # The trap the GRPO trainer job sets first, pointed at a local hold; the script then ends as training would.
    trap = launch._release_on_exit(f"http://127.0.0.1:{port}").replace(launch.HOLD_SERVER, HOLD)
    trap = trap.replace("python3 ", f"{sys.executable} ", 1)
    trainer = subprocess.run(["bash", "-c", f"set -euo pipefail; {trap}; exit {status}"], timeout=120)
    assert trainer.returncode == status
    assert held.wait(30) == 0


@pytest.mark.parametrize("status", [0, 3])
def test_the_trainer_keeps_its_status_when_no_hold_answers(status):
    trap = launch._release_on_exit(f"http://127.0.0.1:{free_port()}", attempts=1).replace(launch.HOLD_SERVER, HOLD)
    trap = trap.replace("python3 ", f"{sys.executable} ", 1)
    trainer = subprocess.run(["bash", "-c", f"set -euo pipefail; {trap}; exit {status}"], timeout=120)
    assert trainer.returncode == status


def test_the_grpo_server_runs_under_the_hold_the_trainer_releases(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["launch", "grpo", "--namespace", "someone"])
    server, trainer = launch.build_jobs(launch.parse_args(), "/stage")
    serve = server[server.index("--") + 3]
    assert serve.startswith(f"set -euo pipefail; python3 {launch.HOLD_SERVER} hold --port {launch.RELEASE_PORT} -- ")
    assert "vllm serve " in serve.split(" -- ", 1)[1]
    train = trainer[trainer.index("--") + 3]
    release = launch._release_on_exit(f"http://${{HF_NETWORK_GROUP_PREFIX}}vllm:{launch.RELEASE_PORT}")
    assert train.startswith(f"set -euo pipefail; {release}; "), "the trap is set before anything can fail"
    assert (REPO_ROOT / launch.HOLD_SERVER.removeprefix("/overlay/")).is_file()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
