#!/usr/bin/env python
"""Holds a rollout server for as long as its trainer runs: ``hold`` runs the server command and exits with its code
when it dies, or stops it and exits 0 once a ``release`` POST reaches the hold's port. A GRPO trainer job releases its
vLLM job on exit, so the server's GPU stops with the run instead of idling to the job timeout.

    python scripts/environments/mference_assistant/hold_server.py hold --port 8001 -- vllm serve MODEL ...
    python scripts/environments/mference_assistant/hold_server.py release http://HOST:8001
"""

import argparse
import http.server
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


class _ReleaseHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.server.released.set()
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args) -> None:
        print(f"hold_server: release from {self.client_address[0]}", file=sys.stderr)


def hold(command: list[str], port: int, stop_grace: float = 60.0) -> int:
    """Runs ``command`` until it exits, returning its code, or until a POST reaches ``port``: then the command gets
    SIGTERM (SIGKILL after ``stop_grace`` seconds) and the hold returns 0."""
    listener = http.server.ThreadingHTTPServer(("", port), _ReleaseHandler)
    listener.released = threading.Event()
    threading.Thread(target=listener.serve_forever, daemon=True).start()
    try:
        child = subprocess.Popen(command)
        while child.poll() is None and not listener.released.wait(1.0):
            pass
        if not listener.released.is_set():
            return child.returncode
        child.terminate()
        try:
            child.wait(stop_grace)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        return 0
    finally:
        listener.shutdown()
        listener.server_close()


def release(url: str, attempts: int = 5, retry_after: float = 10.0) -> bool:
    """POSTs to a hold at ``url``; True once one attempt is answered, False when none of ``attempts`` is."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=10):
                return True
        except (urllib.error.URLError, OSError):
            if attempt + 1 < attempts:
                time.sleep(retry_after)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="action", required=True)
    hold_parser = commands.add_parser("hold", help="Run a server command until it exits or is released.")
    hold_parser.add_argument("--port", type=int, required=True, help="Port the release POST arrives on.")
    hold_parser.add_argument("command", nargs=argparse.REMAINDER, help="The server command, after --.")
    release_parser = commands.add_parser("release", help="Release the hold listening at a URL.")
    release_parser.add_argument("url", help="The hold's URL, e.g. http://HOST:8001.")
    release_parser.add_argument("--attempts", type=int, default=5, help="POSTs to try before giving up.")
    release_parser.add_argument("--retry-after", type=float, default=10.0, help="Seconds between attempts.")
    args = parser.parse_args()
    if args.action == "hold":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("hold needs the server command after --")
        raise SystemExit(hold(command, args.port))
    if not release(args.url, args.attempts, args.retry_after):
        raise SystemExit(f"no hold answered at {args.url}: its server job runs until it exits or times out")
    print(f"released the hold at {args.url}")


if __name__ == "__main__":
    main()
