"""Verify saved submissions and idempotency keys survive a process restart."""
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen


@contextmanager
def server(database):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    env = dict(os.environ, INTERVIEW_DB=str(database), INTERVIEW_MODELS="", OPENROUTER_API_KEY="")
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app:app", "--port", str(port), "--host", "127.0.0.1",
         "--no-access-log"], cwd=Path(__file__).resolve().parents[1], env=env,
    )
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and process.poll() is None:
            try:
                with urlopen(origin + "/api/models", timeout=1):
                    break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError("Test service failed to start")
        yield origin
    finally:
        process.terminate()
        process.wait(timeout=8)


def request(url, body=None):
    payload = None if body is None else json.dumps(body).encode()
    req = Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=5) as response:
        return json.load(response)


def test_session_replay_after_restart(tmp_path):
    database = tmp_path / "restart.db"
    turn = {"kind": "chat", "request_id": "restart-answer-1",
            "text": "I would compare the query plan and p95 latency before and after adding the index."}
    with server(database) as first:
        session = request(first + "/api/sessions", {"role": "Engineering", "round_type": "Technical",
                          "level": "Mid", "resume": "Synthetic engineer with SQL experience."})
        path = "/api/sessions/" + session["id"]
        sent = request(first + path + "/turns", turn)
        usage = request(first + path + "/usage")
    with server(database) as second:
        assert request(second + path)["turns"] == sent["turns"]
        assert request(second + path + "/turns", turn)["turns"] == sent["turns"]
        assert request(second + path + "/usage") == usage
