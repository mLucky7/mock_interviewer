import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

LONG = ("I would first clarify the requirements because the constraints drive the design. For example, "
        "when I led a migration we measured latency, tested alternatives, and the result was a 30% improvement. "
        "The main risk was a failure during cutover, so we added a rollback plan. ") * 2


class Fake:
    def __init__(self):
        self.calls = 0
        self.fail = False
        self.lock = threading.Lock()
        self.stream = False          # emit deltas through context["_on_delta"]
        self.release = threading.Event()
        self.omit = set()            # keys dropped from the provider output
        self.extra = {}              # keys added to the provider output
        self.contexts = []
        self.fail_first = False      # fail only the opening call

    def generate(self, model, context):
        with self.lock:
            self.calls += 1
            n = self.calls
        self.contexts.append(context)
        if self.stream and context.get("_on_delta"):
            context["_on_delta"]("alpha ")
            if not self.release.wait(10):
                raise TimeoutError("not released")
            context["_on_delta"]("beta")
            return {"message": "alpha beta", "model": model, "provider": "fake", "cost_usd": 0.0}
        time.sleep(0.05)
        if self.fail or (self.fail_first and n == 1):
            raise RuntimeError("boom secret-detail")
        out = {"message": f"Question about {context['competency']} (turn {len(context['turns'])})",
               "model": model, "input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001,
               "ttft_ms": 12.0, "latency_ms": 50.0, "provider": "fake", "action": "ask"}
        out.update(self.extra)
        for k in self.omit:
            out.pop(k, None)
        return out


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERVIEW_DB", str(tmp_path / "t.db"))
    from backend import app as appmod
    fake = Fake()
    monkeypatch.setattr(appmod.providers, "generate", fake.generate)
    monkeypatch.setattr(appmod.providers, "models", lambda: ["offline", "other"])
    client = TestClient(appmod.app, base_url="http://localhost")
    return client, fake


def mk(client, **kw):
    body = {"role": "Engineering", "level": "Mid", "round_type": "Technical", "target_minutes": 30,
            "resume": "r", "jd": "j", "model": "offline"}
    body.update(kw)
    r = client.post("/api/sessions", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def turn(client, sid, rid, text=LONG, kind="chat", **kw):
    return client.post(f"/api/sessions/{sid}/turns", json={"request_id": rid, "kind": kind, "text": text, **kw})


def test_create_get_models_and_privacy(env):
    client, _ = env
    assert client.get("/api/models").json() == {"models": ["offline", "other"]}
    s = mk(client)
    assert s["status"] == "active" and s["turns"][0]["speaker"] == "interviewer"
    assert 0 < s["remaining_seconds"] <= 1800
    flat = str(client.get(f"/api/sessions/{s['id']}").json())
    assert "plan" not in flat and "signal" not in flat and "'resume'" not in flat
    assert client.post("/api/sessions", json={"role": "Engineering", "level": "Mid", "round_type": "Technical",
                                              "model": "nope"}).status_code == 422
    assert client.post("/api/sessions", json={"role": "Chef", "level": "Mid", "round_type": "Technical"}).status_code == 422


def test_replay_is_idempotent(env):
    client, fake = env
    s = mk(client)
    base = fake.calls
    a = turn(client, s["id"], "req-00000001").json()
    b = turn(client, s["id"], "req-00000001").json()
    assert fake.calls == base + 1
    assert len(a["turns"]) == len(b["turns"]) == 3
    assert turn(client, s["id"], "req-00000001", text="different").status_code == 409


def test_provider_failure_preserves_answer_and_logs_events(env):
    client, fake = env
    s = mk(client)
    fake.fail = True
    r = turn(client, s["id"], "req-fail0001")
    assert r.status_code == 502 and "secret-detail" not in r.text
    cur = client.get(f"/api/sessions/{s['id']}").json()
    assert cur["turns"][-1]["speaker"] == "candidate" and cur["turns"][-1]["text"] == LONG
    fake.fail = False
    ok = turn(client, s["id"], "req-fail0001")
    assert ok.status_code == 200 and ok.json()["turns"][-1]["speaker"] == "interviewer"
    assert len([t for t in ok.json()["turns"] if t["speaker"] == "candidate"]) == 1
    ev = client.get(f"/api/sessions/{s['id']}/usage").json()["events"]
    assert [e["status"] for e in ev] == ["ok", "error", "ok"]
    assert all({"model", "ttft_ms", "latency_ms", "input_tokens", "output_tokens", "cost_usd"} <= set(e) for e in ev)


def test_concurrent_same_request_runs_once(env):
    client, fake = env
    s = mk(client)
    base = fake.calls
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda _: turn(client, s["id"], "req-same0001"), range(8)))
    assert all(r.status_code == 200 for r in res)
    assert fake.calls == base + 1
    turns = client.get(f"/api/sessions/{s['id']}").json()["turns"]
    assert [t["speaker"] for t in turns].count("candidate") == 1


def test_concurrent_distinct_requests_have_unique_seq(env):
    client, _ = env
    s = mk(client)
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda i: turn(client, s["id"], f"req-dist{i:04d}", kind="note", text=f"n{i}"), range(6)))
    assert all(r.status_code == 200 for r in res)
    seqs = [t["seq"] for t in client.get(f"/api/sessions/{s['id']}").json()["turns"]]
    assert seqs == sorted(set(seqs)) and len(seqs) == 7


def test_notes_get_no_reply_and_validation(env):
    client, fake = env
    s = mk(client)
    base = fake.calls
    r = turn(client, s["id"], "req-note0001", kind="note", text="scratch")
    assert r.status_code == 200 and fake.calls == base and r.json()["turns"][-1]["kind"] == "note"
    assert turn(client, s["id"], "req-empty001", text="   ").status_code == 422
    assert turn(client, s["id"], "bad id!", text="x").status_code == 422
    assert turn(client, s["id"], "req-kind0001", kind="audio").status_code == 422
    assert turn(client, s["id"], "req-big00001", text="x" * 20001).status_code == 422


def test_hints_limited(env):
    client, _ = env
    s = mk(client)
    for i in range(3):
        assert turn(client, s["id"], f"req-hint{i:04d}", text=f"hint please {i}", hint=True).status_code == 200
    assert turn(client, s["id"], "req-hint9999", text="another", hint=True).status_code == 409
    assert client.get(f"/api/sessions/{s['id']}").json()["hints_remaining"] == 0


def test_report_final_only_and_uncertainty(env):
    client, _ = env
    s = mk(client)
    sid = s["id"]
    turn(client, sid, "req-rep00001")
    assert client.get(f"/api/sessions/{sid}/report").status_code == 409
    assert client.get(f"/api/sessions/{sid}/report.pdf").status_code == 409
    turn(client, sid, "req-rep00002")
    turn(client, sid, "req-rep00003")
    fin = client.post(f"/api/sessions/{sid}/finish").json()
    assert fin["status"] == "completed"
    assert client.post(f"/api/sessions/{sid}/finish").json()["status"] == "completed"
    rep = client.get(f"/api/sessions/{sid}/report").json()
    assert rep["label"] and rep["summary"]
    scores = [c["score"] for c in rep["competencies"]]
    assert any(x is None for x in scores) and any(isinstance(x, float) for x in scores)
    ids = {t["id"] for t in fin["turns"] if t["speaker"] == "candidate"}
    for c in rep["competencies"]:
        for ev in c["evidence"]:
            assert ev["turn_id"] in ids and ev["quote"]
    pdf = client.get(f"/api/sessions/{sid}/report.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF") and pdf.content.rstrip().endswith(b"%%EOF")
    assert turn(client, sid, "req-after001").status_code == 409
    # replay of an already-processed request still works after finish
    assert turn(client, sid, "req-rep00001").status_code == 200


def test_delete_removes_everything(env):
    client, _ = env
    s = mk(client)
    sid = s["id"]
    turn(client, sid, "req-del00001")
    assert client.delete(f"/api/sessions/{sid}").json() == {"deleted": True}
    for path in ("", "/report", "/report.pdf", "/usage"):
        assert client.get(f"/api/sessions/{sid}{path}").status_code == 404
    assert turn(client, sid, "req-del00002").status_code == 404
    assert client.delete(f"/api/sessions/{sid}").status_code == 404
    assert client.post(f"/api/sessions/{sid}/finish").status_code == 404
    from backend import app as appmod
    with appmod.db() as c:
        for t in ("turns", "requests", "events"):
            assert c.execute(f"SELECT COUNT(*) FROM {t} WHERE session_id=?", (sid,)).fetchone()[0] == 0


def test_time_expiry(env):
    client, _ = env
    s = mk(client)
    from backend import app as appmod
    with appmod.tx() as c:
        c.execute("UPDATE sessions SET started_at=started_at-100000 WHERE id=?", (s["id"],))
    assert client.get(f"/api/sessions/{s['id']}").json()["remaining_seconds"] == 0
    r = turn(client, s["id"], "req-time0001")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "time_expired"
    assert client.post(f"/api/sessions/{s['id']}/finish").status_code == 200


def test_host_and_origin_protection(env):
    client, _ = env
    assert client.get("/api/models", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/sessions", headers={"Origin": "http://evil.example"},
                       json={"role": "QA", "level": "Junior", "round_type": "Technical"}).status_code == 403
    assert client.get("/api/models", headers={"Origin": "http://localhost"}).status_code == 200


def test_preview(env):
    client, _ = env
    r = client.post("/api/preview?filename=cv.txt", content=b"Hello resume")
    assert r.json()["text"] == "Hello resume"
    assert client.post("/api/preview?filename=cv.exe", content=b"x").status_code == 415
    assert client.post("/api/preview?filename=cv.txt", content=b"x" * (2 * 1024 * 1024 + 1)).status_code == 413
    assert client.post("/api/preview?filename=cv.txt", content=b"").status_code == 422
    assert client.post("/api/preview?filename=cv.pdf", content=b"not a pdf").status_code == 415
    assert client.post("/api/preview?filename=cv.docx", content=b"not a zip").status_code == 422
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml",
                   '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                   "<w:p><w:r><w:t>Jane Doe</w:t></w:r></w:p></w:body></w:document>")
    assert client.post("/api/preview?filename=cv.docx", content=buf.getvalue()).json()["text"] == "Jane Doe"


def test_sse_stream(env):
    client, _ = env
    s = mk(client)
    r = client.post(f"/api/sessions/{s['id']}/turns", headers={"Accept": "text/event-stream"},
                    json={"request_id": "req-sse00001", "kind": "chat", "text": LONG})
    assert r.status_code == 200 and "event: delta" in r.text and "event: done" in r.text
    r2 = client.post(f"/api/sessions/{s['id']}/turns", headers={"Accept": "text/event-stream"},
                     json={"request_id": "req-sse00001", "kind": "chat", "text": "changed"})
    assert "event: error" in r2.text


def sse_events(text):
    out = []
    for block in text.split("\n\n"):
        if block.startswith("event: "):
            name, data = block.split("\n", 1)
            out.append((name[7:], json.loads(data[6:])))
    return out


def test_sse_fallback_replays_reply_once_without_deltas(env):
    client, fake = env
    s = mk(client)
    h = {"Accept": "text/event-stream"}
    r = client.post(f"/api/sessions/{s['id']}/turns", headers=h,
                    json={"request_id": "req-fb000001", "kind": "chat", "text": LONG})
    ev = sse_events(r.text)
    reply = ev[-1][1]["turns"][-1]["text"]
    assert "".join(d["text"] for n, d in ev if n == "delta") == reply
    calls = fake.calls
    r2 = client.post(f"/api/sessions/{s['id']}/turns", headers=h,
                     json={"request_id": "req-fb000001", "kind": "chat", "text": LONG})
    assert fake.calls == calls
    assert "".join(d["text"] for n, d in sse_events(r2.text) if n == "delta") == reply


def test_sse_chunks_arrive_before_completion(env):
    uvicorn = pytest.importorskip("uvicorn")
    import httpx
    import socket
    client, fake = env
    from backend import app as appmod
    s = mk(client)
    fake.stream = True
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(appmod.app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started
        buf = ""
        with httpx.stream("POST", f"http://127.0.0.1:{port}/api/sessions/{s['id']}/turns", timeout=20,
                          headers={"Accept": "text/event-stream"},
                          json={"request_id": "req-live0001", "kind": "chat", "text": LONG}) as r:
            it = r.iter_text()
            while "alpha" not in buf:
                buf += next(it)
            # first chunk arrived while the provider is still blocked: stream is genuinely incremental
            assert not fake.release.is_set() and "event: done" not in buf
            fake.release.set()
            for part in it:
                buf += part
        ev = sse_events(buf)
        assert "".join(d["text"] for n, d in ev if n == "delta") == "alpha beta"
        assert ev[-1][0] == "done" and ev[-1][1]["turns"][-1]["text"] == "alpha beta"
        assert fake.calls == 2
    finally:
        fake.release.set()
        server.should_exit = True
        th.join(5)


def test_saved_answer_is_exact_and_whitespace_rejected(env):
    client, _ = env
    s = mk(client)
    code = "\n    def f(x):\n        return x  \n\n"
    r = turn(client, s["id"], "req-code0001", kind="code", text=code)
    assert r.json()["turns"][-2]["text"] == code
    assert turn(client, s["id"], "req-ws000001", text=" \n\t ").status_code == 422
    assert turn(client, s["id"], "req-ws000002", kind="code", text="\n\n").status_code == 422


def test_create_validation_and_personas(env):
    client, _ = env
    base = {"role": "QA", "level": "Mid", "round_type": "Technical", "model": "offline"}
    assert client.post("/api/sessions", json={**base, "resume": "r", "target_minutes": 45}).status_code == 422
    assert client.post("/api/sessions", json={**base, "target_minutes": 30}).status_code == 422
    assert client.post("/api/sessions", json={**base, "resume": "  \n"}).status_code == 422
    for role, name in [("Engineering", "Alex"), ("QA", "Alex"), ("AI Engineering", "Alex"),
                       ("Program Management", "Jordan"), ("Product Management", "Jordan")]:
        assert mk(client, role=role, target_minutes=60)["persona"].startswith(name)


def test_plan_deterministic_across_sessions(env):
    client, fake = env
    from backend import app as appmod
    plans = []
    for _ in range(2):
        s = mk(client, role="AI Engineering", level="Senior", round_type="System design")
        with appmod.db() as c:
            plans.append(c.execute("SELECT plan FROM sessions WHERE id=?", (s["id"],)).fetchone()[0])
    assert plans[0] == plans[1]
    assert fake.contexts[0]["competency"] == fake.contexts[1]["competency"]


def test_hint_private_capped_and_unscored(env):
    client, fake = env
    s = mk(client)
    sid = s["id"]
    r = turn(client, sid, "req-hq000001", text="I'm stuck, can I get a hint?")
    assert r.status_code == 200 and r.json()["hints_used"] == 1
    assert fake.contexts[-1]["hint"]
    assert "plan" not in str(r.json()) and fake.contexts[-1]["hint"] not in str(r.json())
    from backend import app as appmod
    with appmod.db() as c:
        assert c.execute("SELECT signal FROM turns WHERE speaker='candidate'").fetchone()[0] is None
    for i in range(3):
        turn(client, sid, f"req-hq00010{i}", text="I have no idea, hint please")
    cur = client.get(f"/api/sessions/{sid}").json()
    assert cur["hints_used"] == 3 and cur["hints_remaining"] == 0
    r = turn(client, sid, "req-hq000009", text="still stuck, hint?")  # detected request over cap: no hint, no error
    assert r.status_code == 200 and fake.contexts[-1]["hint"] is None


def test_greeting_and_nerves_unscored_but_substantive_scored(env):
    client, _ = env
    from backend import app as appmod
    s = mk(client)
    sid = s["id"]
    turn(client, sid, "req-gr000001", text="Hi! I'm doing well, ready to start.")
    turn(client, sid, "req-gr000002", text="I'm a bit nervous.")
    turn(client, sid, "req-gr000003")
    with appmod.db() as c:
        sig = [r[0] for r in c.execute("SELECT signal FROM turns WHERE speaker='candidate' ORDER BY seq")]
        plan = json.loads(c.execute("SELECT plan FROM sessions WHERE id=?", (sid,)).fetchone()[0])
    assert sig[0] is None and sig[1] is None and sig[2] is not None
    assert sum(plan["answers"].values()) == 1


def test_usage_nulls_versions_and_unknown_total(env):
    client, fake = env
    fake.omit = {"input_tokens", "output_tokens", "cost_usd"}
    fake.extra = {"model": "vendor/model-2025-01", "model_version": "2025-01", "prompt_version": "p3"}
    s = mk(client)
    u = client.get(f"/api/sessions/{s['id']}/usage").json()
    e = u["events"][0]
    assert e["input_tokens"] is None and e["output_tokens"] is None and e["cost_usd"] is None
    assert e["model"] == "vendor/model-2025-01" and e["model_version"] == "2025-01" and e["prompt_version"] == "p3"
    assert u["total_cost_usd"] is None
    fake.omit, fake.extra = set(), {}
    s2 = mk(client)
    assert client.get(f"/api/sessions/{s2['id']}/usage").json()["total_cost_usd"] == 0.001
    fake.fail = True
    turn(client, s2["id"], "req-us000001")
    assert client.get(f"/api/sessions/{s2['id']}/usage").json()["total_cost_usd"] is None


def test_opening_failure_uses_disclosed_fallback_and_records_error(env):
    client, fake = env
    fake.fail_first = True
    s = mk(client)
    first = s["turns"][0]
    assert first["speaker"] == "interviewer" and "unavailable" in first["text"] and "secret" not in first["text"]
    ev = client.get(f"/api/sessions/{s['id']}/usage").json()["events"]
    assert len(ev) == 1 and ev[0]["status"] == "error" and ev[0]["error"] == "RuntimeError"
    # the candidate's check-in reply is not scored; the session continues normally
    assert turn(client, s["id"], "req-op000001", text="Yes, ready.").status_code == 200
