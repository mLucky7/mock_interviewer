"""Run the local release checks, including a full synthetic benchmark."""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="offline")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--browser-channel", default=os.environ.get("INTERVIEW_BROWSER_CHANNEL"), help="Installed Playwright browser channel (e.g. chrome)")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "benchmark")
    args = parser.parse_args()
    if not args.browser_channel and os.name == "nt":
        chrome = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Google/Chrome/Application/chrome.exe"
        if chrome.is_file():
            args.browser_channel = "chrome"
    local_python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = str(local_python) if local_python.exists() else sys.executable
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        sys.exit("Node and npm are required for the candidate interface.")
    subprocess.run([npm, "run", "build"], cwd=ROOT / "frontend", check=True)
    with tempfile.TemporaryDirectory(prefix="interview-eval-") as data:
        env = dict(os.environ, INTERVIEW_DB=str(Path(data) / "session.db"), PYTHONUTF8="1")
        subprocess.run([python, "-m", "pytest", "-q"], cwd=ROOT, env=env, check=True)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        server = subprocess.Popen([python, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", str(port), "--no-access-log"], cwd=ROOT, env=env)
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("API exited before becoming ready")
                try:
                    with urlopen(url + "/api/models", timeout=1) as response:
                        json.load(response)
                    break
                except OSError:
                    time.sleep(.15)
            else:
                raise RuntimeError("API startup timed out")
            browser = [python, "scripts/browser_smoke.py", "--base-url", url]
            if args.browser_channel:
                browser += ["--channel", args.browser_channel]
            subprocess.run(browser, env=env, cwd=ROOT, check=True)
            subprocess.run([python, "-m", "benchmark.run", "--base-url", url, "--models", args.models, "--repetitions", str(args.repetitions), "--out", str(args.out.resolve())], env=env, cwd=ROOT, check=True)
        finally:
            server.terminate()
            try:
                server.wait(8)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
