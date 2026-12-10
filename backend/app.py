"""Mock interviewer HTTP API (FastAPI + SQLite).

Design notes
- Sessions, turns, idempotency records and usage events live in SQLite (INTERVIEW_DB).
- The adaptive role plan (competency order, hints, difficulty) is private: it is stored
  in the session row and never serialized to clients.
- Only submitted turns (chat/note/code) exist server-side; drafts are never sent.
- A candidate answer is committed (with its idempotency record) BEFORE the provider is
  called. Replays with the same request_id never re-invoke the provider once the reply
  is stored; a failed/pending request is retried on replay.
- Evidence and report are only available after the session is finished. An answer is credited only to the
  competency of the question it answered (introductions and collision/concurrency probes earn none), and
  quotes are verbatim bounded slices of the submitted text, cited by turn.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import sqlite3
import textwrap
import threading
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import queue

from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from backend import providers

ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD = 2 * 1024 * 1024
MAX_TEXT = 20000
MAX_HINTS = 3
GRACE_SECONDS = 0
MAX_DOCX_XML = 10 * 1024 * 1024
MAX_PDF_PAGES = 40

ROLES = ["Engineering", "QA", "AI Engineering", "Program Management", "Product Management"]

# ---------------------------------------------------------------- role plans
ROLE_COMPETENCIES = {
    "Engineering": [
        ("Problem solving", "Restate the problem, start with a simple approach, then optimise."),
        ("Code quality", "Talk about naming, tests, and how you would keep it maintainable."),
        ("Debugging", "Describe how you would reproduce, isolate and verify a fix."),
        ("Data structures & complexity", "Consider time/space complexity and which structure fits."),
        ("Collaboration", "Use a concrete example with your role and the outcome."),
    ],
    "QA": [
        ("Test design", "Think equivalence classes, boundaries and risk-based priorities."),
        ("Automation", "Cover what to automate, tooling, flakiness and maintenance."),
        ("Bug analysis", "Describe reproduction steps, severity, and root-cause hunting."),
        ("Risk assessment", "Rank by user impact and likelihood."),
        ("Collaboration", "Use a concrete example with developers or product."),
    ],
    "AI Engineering": [
        ("ML fundamentals", "Consider bias/variance, data leakage and baselines."),
        ("Evaluation & metrics", "Pick metrics tied to the product goal; mention offline vs online."),
        ("Data pipelines", "Think data quality, versioning, drift and labeling."),
        ("LLM/system integration", "Cover prompts, retrieval, latency, cost and guardrails."),
        ("Responsible AI", "Mention safety, privacy, bias monitoring and fallbacks."),
    ],
    "Program Management": [
        ("Planning & scheduling", "Break down milestones, dependencies and the critical path."),
        ("Risk management", "Name risks, owners, mitigations and triggers."),
        ("Stakeholder communication", "Tailor the message and cadence to the audience."),
        ("Prioritization", "State the criteria and the trade-offs you accepted."),
        ("Execution & delivery", "Give a concrete delivery example with measurable results."),
    ],
    "Product Management": [
        ("Product sense", "Start from the user, the problem, then solution options."),
        ("Prioritization", "Use an explicit framework and justify the trade-offs."),
        ("Metrics & experimentation", "Define success, guardrail metrics and the experiment design."),
        ("Strategy", "Connect the decision to market, differentiation and goals."),
        ("Stakeholder management", "Show how you aligned engineering, design and business."),
    ],
}
BEHAVIORAL = [
    ("Ownership", "Use STAR: situation, task, your action, measurable result."),
    ("Conflict resolution", "Focus on your actions and what you learned."),
    ("Communication", "Show how you adapted to your audience."),
    ("Learning & growth", "Pick a real failure and what changed afterwards."),
]
DESIGN = [
    ("Requirements & scoping", "Clarify users, scale, constraints before drawing boxes."),
    ("Architecture & trade-offs", "Compare at least two options and justify the choice."),
    ("Scalability & reliability", "Discuss bottlenecks, failure modes and monitoring."),
]
ALEX = "Alex - Senior interviewer, direct and curious"
JORDAN = "Jordan - Senior interviewer, warm and structured"
PERSONA_BY_ROLE = {"Engineering": ALEX, "QA": ALEX, "AI Engineering": ALEX,
                   "Program Management": JORDAN, "Product Management": JORDAN}
LEVEL_DIFFICULTY = {"Junior": 2, "Mid": 3, "Senior": 4}
RUBRIC_VERSION = "practice-rubric-2026-12-11.1"  # bump when answer_signal / report scoring changes
# Interviewer actions whose question is NOT about the private target competency (generic check-in,
# thread-specific collision/concurrency probes, closing). Answers to them are never credited to a competency.
NON_COMPETENCY_ACTIONS = {"opening", "wrap", "fallback_checkin", "collision_probe", "race_probe",
                          "concurrency_probe"}


def difficulty_band(level: str) -> tuple:
    """Adaptive difficulty may move one step either side of the level's base, never across levels."""
    base = LEVEL_DIFFICULTY[level]
    return max(1, base - 1), min(5, base + 1)


def build_plan(role: str, level: str, round_type: str) -> dict:
    """Deterministic private plan: identical for the same role/round/level, independent of session id."""
    base = ROLE_COMPETENCIES[role]
    if round_type == "Behavioral":
        comps = BEHAVIORAL + base[:1]
    elif round_type == "System design":
        comps = DESIGN + base[:2]
    else:
        comps = list(base)
    rng = random.Random(f"{role}|{round_type}|{level}")
    first, rest = comps[0], comps[1:]
    rng.shuffle(rest)
    comps = [first] + rest
    return {
        "comps": [c[0] for c in comps],
        "hints": {c[0]: c[1] for c in comps},
        "answers": {c[0]: 0 for c in comps},
        "cur": comps[0][0],
        "difficulty": LEVEL_DIFFICULTY[level],
    }


def answer_signal(text: str, kind: str) -> float:
    """Heuristic 0..1 quality signal for a submitted answer (not a hiring verdict)."""
    t = text.lower()
    words = len(t.split())
    if kind == "code":
        s = min(len(text.strip().splitlines()) / 25, 1) * 0.4
        for pat in (r"\b(def|function|class|fn|func)\b", r"\breturn\b", r"\b(for|while|map|filter)\b",
                    r"\b(assert|test|expect)\b", r"(#|//|/\*)"):
            if re.search(pat, t):
                s += 0.12
        return round(min(s, 1.0), 3)
    s = min(words / 120, 1) * 0.45
    for pat in (r"\d", r"\b(because|since|therefore|so that|trade-?off)", r"\b(for example|for instance|when i|i once)\b",
                r"\b(test|measure|metric|result|impact|improv)", r"\b(risk|edge case|failure|constraint|alternative)"):
        if re.search(pat, t):
            s += 0.11
    return round(min(s, 1.0), 3)


_RE_GREETING = re.compile(
    r"^\W*(hi|hello|hey|howdy|greetings|good\s+(morning|afternoon|evening)|thanks?|thank\s+you|"
    r"nice\s+to\s+meet\s+you|pleasure|(i\s*am|i'?m)\s+(doing\s+)?(good|great|fine|well|ready|okay|ok)|"
    r"doing\s+(good|great|fine|well)|ready|sure|yes|ok(ay)?|sounds\s+good|let'?s\s+(start|begin|go))\b", re.I)
_RE_NERVES = re.compile(
    r"\b(nervous|anxious|anxiety|panic\w*|blank|freez\w*|stress\w*|scared|shaking|overwhelm\w*)\b", re.I)
_RE_HINT = re.compile(r"\b(hint|stuck|no idea|don'?t know|do not know|not sure how|give me a clue)\b", re.I)


def _nwords(text: str) -> int:
    return len(text.split())


def asks_hint(text: str) -> bool:
    fn = getattr(providers, "requests_hint", None)
    if callable(fn):
        try:
            return bool(fn(text))
        except Exception:
            return False
    return _nwords(text) <= 40 and bool(_RE_HINT.search(text))


_RE_CLAUSE = re.compile(r"[.!?;,\n]+|\s+(?:but|though|although)\s+", re.I)
# A clause that also states an action/approach is content, even if it mentions e.g. "stress test".
_RE_ACTION = re.compile(r"\b(would|will|could|use|using|add|build|test\w*|design|implement|start|sort\w*|"
                        r"because|measure\w*|deploy\w*|query|cache|index)\b", re.I)


def substantive_text(text: str) -> str:
    """The answer with greeting/check-in and self-reported nerves clauses removed (content is kept)."""
    if _nwords(text) <= 15 and _RE_GREETING.match(text):
        return ""
    keep = []
    for cl in _RE_CLAUSE.split(text):
        w = cl.split()
        if not w:
            continue
        if len(w) <= 8 and _RE_GREETING.match(cl):
            continue
        if len(w) <= 12 and _RE_NERVES.search(cl) and not _RE_ACTION.search(cl):
            continue
        keep.append(" ".join(w))
    return " ".join(keep)


def is_non_evidence(text: str) -> bool:
    """Greetings/check-ins and nerves remarks alone are not evidence; substantive content in the same
    message (e.g. "I'm nervous, but I would ...") still is."""
    sub = _nwords(substantive_text(text))
    return sub == 0 or (sub < 4 and sub < _nwords(text))


def next_competency(plan: dict, last_signal: Optional[float], answered: Optional[str] = None) -> None:
    cur = answered or plan["cur"]
    if last_signal is not None and last_signal < 0.3 and plan["answers"][cur] < 2:
        plan["cur"] = cur
        return  # probe again on weak answers
    plan["cur"] = min(plan["comps"], key=lambda c: (plan["answers"][c], plan["comps"].index(c)))


# ---------------------------------------------------------------- database
_schema_done: set = set()
_schema_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY, status TEXT NOT NULL, persona TEXT NOT NULL, role TEXT NOT NULL,
  level TEXT NOT NULL, round_type TEXT NOT NULL, target_minutes INTEGER NOT NULL,
  resume TEXT NOT NULL, jd TEXT NOT NULL, model TEXT NOT NULL, plan TEXT NOT NULL,
  hints_used INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, started_at REAL NOT NULL,
  ended_at REAL, report TEXT);
CREATE TABLE IF NOT EXISTS turns(
  id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL, speaker TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
  competency TEXT, signal REAL, created_at REAL NOT NULL, UNIQUE(session_id, seq));
CREATE TABLE IF NOT EXISTS requests(
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, request_id TEXT NOT NULL,
  fingerprint TEXT NOT NULL, turn_id TEXT NOT NULL, reply_turn_id TEXT, hint INTEGER NOT NULL DEFAULT 0,
  state TEXT NOT NULL, PRIMARY KEY(session_id, request_id));
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  turn_id TEXT, request_id TEXT, model TEXT, provider TEXT, ttft_ms REAL, latency_ms REAL,
  input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, status TEXT NOT NULL, error TEXT,
  action TEXT, created_at REAL NOT NULL, model_version TEXT, prompt_version TEXT);
"""


def db_path() -> str:
    p = os.environ.get("INTERVIEW_DB") or str(ROOT / "data" / "interview.db")
    if p != ":memory:":
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    return p


def connect() -> sqlite3.Connection:
    path = db_path()
    c = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    c.execute("PRAGMA busy_timeout=30000")
    with _schema_lock:
        if path not in _schema_done:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)
            have = {r["name"] for r in c.execute("PRAGMA table_info(events)")}
            for col in ("model_version", "prompt_version"):
                if col not in have:
                    c.execute(f"ALTER TABLE events ADD COLUMN {col} TEXT")
            _schema_done.add(path)
    return c


@contextmanager
def db():
    c = connect()
    try:
        yield c
    finally:
        c.close()


@contextmanager
def tx():
    c = connect()
    try:
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
        except BaseException:
            c.execute("ROLLBACK")
            raise
        else:
            c.execute("COMMIT")
    finally:
        c.close()


_locks: dict = {}  # sid -> [lock, holders+waiters]; entries are dropped when unused, so memory stays bounded
_locks_guard = threading.Lock()


@contextmanager
def session_lock(sid: str):
    with _locks_guard:
        ent = _locks.setdefault(sid, [threading.Lock(), 0])
        ent[1] += 1
    try:
        with ent[0]:
            yield
    finally:
        with _locks_guard:
            ent[1] -= 1
            if ent[1] == 0 and _locks.get(sid) is ent:
                del _locks[sid]


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(os.environ.get(name, default))))
    except ValueError:
        return default


# Pilot scope: at most this many provider calls in flight across all sessions; others wait, then fail
# as a retryable provider error (the candidate's answer is already saved).
PROVIDER_CONCURRENCY = _env_int("INTERVIEW_PROVIDER_CONCURRENCY", 4, 1, 16)
PROVIDER_WAIT_SECONDS = 120
_provider_slots = threading.BoundedSemaphore(PROVIDER_CONCURRENCY)


def err(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


# ---------------------------------------------------------------- models
class SessionIn(BaseModel):
    role: Literal["Engineering", "QA", "AI Engineering", "Program Management", "Product Management"]
    level: Literal["Junior", "Mid", "Senior"]
    round_type: Literal["Technical", "Behavioral", "System design"]
    target_minutes: Literal[30, 60] = 30
    resume: str = Field(max_length=MAX_TEXT)
    jd: str = Field("", max_length=MAX_TEXT)
    model: str = Field("offline", min_length=1, max_length=64)

    @field_validator("resume")
    @classmethod
    def _resume_nonblank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("resume is required")
        return v


class TurnIn(BaseModel):
    request_id: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    kind: Literal["chat", "note", "code"]
    text: str = Field(max_length=MAX_TEXT)
    hint: bool = False


# ---------------------------------------------------------------- helpers
def _remaining(s) -> int:
    end = s["ended_at"] or time.time()
    return max(0, int(s["target_minutes"] * 60 - (end - s["started_at"])))


def _session_json(c, sid: str) -> dict:
    s = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    if not s:
        raise err(404, "not_found", "Session not found")
    turns = c.execute("SELECT id,seq,speaker,kind,text,created_at FROM turns WHERE session_id=? ORDER BY seq",
                      (sid,)).fetchall()
    return {
        "id": s["id"], "status": s["status"], "persona": s["persona"], "role": s["role"],
        "level": s["level"], "round_type": s["round_type"], "target_minutes": s["target_minutes"],
        "model": s["model"], "remaining_seconds": _remaining(s), "hints_used": s["hints_used"],
        "hints_remaining": max(0, MAX_HINTS - s["hints_used"]),
        "created_at": s["created_at"], "ended_at": s["ended_at"],
        "turns": [dict(t) for t in turns],
    }


def _num(v, cast, default=None):
    try:
        return cast(v)
    except (TypeError, ValueError):
        return default


def _insert_turn(c, sid, speaker, kind, text, competency=None, signal=None) -> str:
    tid = uuid.uuid4().hex[:12]
    seq = c.execute("SELECT COALESCE(MAX(seq),0)+1 FROM turns WHERE session_id=?", (sid,)).fetchone()[0]
    c.execute("INSERT INTO turns(id,session_id,seq,speaker,kind,text,competency,signal,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
              (tid, sid, seq, speaker, kind, text, competency, signal, time.time()))
    return tid


def _record_event(c, sid, turn_id, request_id, model, out, status, error=None, wall_ms=None):
    out = out or {}
    c.execute(
        "INSERT INTO events(session_id,turn_id,request_id,model,provider,ttft_ms,latency_ms,input_tokens,"
        "output_tokens,cost_usd,status,error,action,created_at,model_version,prompt_version) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (sid, turn_id, request_id, str(out.get("model") or model), out.get("provider"),
         _num(out.get("ttft_ms"), float), _num(out.get("latency_ms"), float, wall_ms),
         _num(out.get("input_tokens"), int), _num(out.get("output_tokens"), int),
         _num(out.get("cost_usd"), float), status, error,
         str(out["action"]) if out.get("action") is not None else None, time.time(),
         _opt_str(out.get("model_version") if out.get("model_version") is not None else out.get("version")),
         _opt_str(out.get("prompt_version"))))


def _opt_str(v):
    return None if v is None else str(v)


def _fallback_checkin(persona: str) -> str:
    return (f"Hi, I'm {persona.split(' - ')[0]}. (Notice: the interviewer model was unavailable, so this is a "
            "local check-in message.) Before we begin, how are you feeling, and are you ready to start?")


def _generate(sid: str, request_id: Optional[str], on_delta=None) -> None:
    """Call the provider for the next interviewer message and persist it plus a usage event."""
    with db() as c:
        s = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        if not s:
            raise err(404, "not_found", "Session not found")
        rows = c.execute("SELECT speaker,kind,text FROM turns WHERE session_id=? ORDER BY seq", (sid,)).fetchall()
        hint_req, cand_turn = 0, None
        if request_id:
            r = c.execute("SELECT hint,turn_id FROM requests WHERE session_id=? AND request_id=?",
                          (sid, request_id)).fetchone()
            if r:
                hint_req, cand_turn = r["hint"], r["turn_id"]
    plan = json.loads(s["plan"])
    remaining = _remaining(s)
    ctx = {
        "role": s["role"], "level": s["level"], "round_type": s["round_type"], "persona": s["persona"],
        "resume": s["resume"], "jd": s["jd"], "turns": [dict(r) for r in rows],
        "competency": plan["cur"], "difficulty": plan["difficulty"],
        "hint": plan["hints"].get(plan["cur"]) if hint_req else None,
        "wrapping": remaining <= max(120, int(s["target_minutes"] * 60 * 0.15)),
    }
    if on_delta is not None:
        ctx["_on_delta"] = on_delta
    t0 = time.perf_counter()
    out, error = None, None
    try:
        if not _provider_slots.acquire(timeout=PROVIDER_WAIT_SECONDS):
            raise TimeoutError("provider capacity busy")
        try:
            out = providers.generate(s["model"], ctx)
        finally:
            _provider_slots.release()
        if not isinstance(out, dict) or not isinstance(out.get("message"), str) or not out["message"].strip():
            raise ValueError("empty provider message")
    except Exception as e:  # provider failures must never lose the candidate's answer
        error = type(e).__name__
    wall = (time.perf_counter() - t0) * 1000
    with tx() as c:
        if not c.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
            raise err(404, "not_found", "Session was deleted")
        if error and not request_id:
            # Opening failure: disclosed local check-in so the session is usable; the error is still recorded.
            tid = _insert_turn(c, sid, "interviewer", "chat", _fallback_checkin(s["persona"]))
            _record_event(c, sid, tid, None, s["model"], {"action": "fallback_checkin"}, "error", error, wall)
            return
        if error:
            _record_event(c, sid, cand_turn, request_id, s["model"], None, "error", error, wall)
            c.execute("UPDATE requests SET state='failed' WHERE session_id=? AND request_id=?", (sid, request_id))
        else:
            # Tag the question with the competency it actually targets; the opening (introduction) and
            # thread-specific probes are not competency questions, so answers to them earn no evidence.
            targeted = bool(request_id) and str(out.get("action") or "") not in NON_COMPETENCY_ACTIONS
            tid = _insert_turn(c, sid, "interviewer", "chat", out["message"].strip(),
                               plan["cur"] if targeted else None)
            _record_event(c, sid, tid, request_id, s["model"], out, "ok", None, wall)
            if request_id:
                c.execute("UPDATE requests SET state='done', reply_turn_id=? WHERE session_id=? AND request_id=?",
                          (tid, sid, request_id))
    if error:
        raise err(502, "provider_error",
                  "The interviewer model failed. Your answer was saved; resend with the same request_id to retry.")


def _submit(sid: str, body: TurnIn) -> str:
    """Stage 1: validate + persist the candidate turn and idempotency record. Returns 'done' or 'generate'."""
    text = body.text  # saved exactly as typed (code indentation matters); whitespace-only is rejected
    if not text.strip():
        raise err(422, "empty_text", "Text must not be empty")
    fp = hashlib.sha256(f"{body.kind}\0{int(body.hint)}\0{text}".encode()).hexdigest()
    with tx() as c:
        s = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        if not s:
            raise err(404, "not_found", "Session not found")
        r = c.execute("SELECT * FROM requests WHERE session_id=? AND request_id=?", (sid, body.request_id)).fetchone()
        if r:
            if r["fingerprint"] != fp:
                raise err(409, "idempotency_conflict", "request_id was already used with different content")
            if r["state"] == "done" or s["status"] != "active":
                return "done"
            return "generate"
        if s["status"] != "active":
            raise err(409, "session_completed", "Session is finished")
        if _remaining(s) <= GRACE_SECONDS:
            raise err(409, "time_expired", "Time is up; finish the session to see your report")
        plan = json.loads(s["plan"])
        explicit = body.hint and body.kind == "chat"
        if explicit and s["hints_used"] >= MAX_HINTS:
            raise err(409, "hint_limit", "No hints remaining")
        asked = explicit or (body.kind == "chat" and asks_hint(text))
        hint = asked and s["hints_used"] < MAX_HINTS  # private hint is capped
        # Evidence belongs to the question that was actually asked (the latest interviewer turn), not to
        # whatever the plan points at now. Introductions and collision/concurrency probes carry no competency.
        q = c.execute("SELECT competency FROM turns WHERE session_id=? AND speaker='interviewer' "
                      "ORDER BY seq DESC LIMIT 1", (sid,)).fetchone()
        answered = q["competency"] if q and q["competency"] in plan["answers"] else None
        signal = None
        if (answered and body.kind in ("chat", "code") and not asked
                and not (body.kind == "chat" and is_non_evidence(text))):
            signal = answer_signal(substantive_text(text) if body.kind == "chat" else text, body.kind)
        tid = _insert_turn(c, sid, "candidate", body.kind, text, answered, signal)
        if signal is not None:
            plan["answers"][answered] += 1
            lo, hi = difficulty_band(s["level"])
            step = 1 if signal > 0.65 else -1 if signal < 0.3 else 0
            plan["difficulty"] = max(lo, min(hi, plan["difficulty"] + step))
            next_competency(plan, signal, answered)
        state = "done" if body.kind == "note" else "pending"
        c.execute("INSERT INTO requests(session_id,request_id,fingerprint,turn_id,hint,state) VALUES(?,?,?,?,?,?)",
                  (sid, body.request_id, fp, tid, int(hint), state))
        c.execute("UPDATE sessions SET plan=?, hints_used=hints_used+? WHERE id=?",
                  (json.dumps(plan), int(hint), sid))
        return "done" if state == "done" else "generate"


# ---------------------------------------------------------------- report
def _quote(text: str, n: int = 240) -> str:
    """A verbatim, bounded slice of the submitted text (always an exact substring; whitespace and code
    indentation are preserved). Display formatting such as ellipses belongs to the presentation layer."""
    s = text.strip()
    if len(s) <= n:
        return s
    cut = s[:n]
    sp = max(cut.rfind(" "), cut.rfind("\n"))
    if sp >= n // 2:
        cut = cut[:sp]
    return cut.rstrip()


def _evidence(t) -> dict:
    q = _quote(t["text"])
    return {"turn_id": t["id"], "seq": t["seq"], "kind": t["kind"], "quote": q,
            "truncated": len(q) < len(t["text"].strip())}


def build_report(c, sid: str) -> dict:
    s = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    plan = json.loads(s["plan"])
    cand = c.execute("SELECT id,seq,kind,text,competency,signal FROM turns WHERE session_id=? AND speaker='candidate' "
                     "AND signal IS NOT NULL AND competency IS NOT NULL ORDER BY seq", (sid,)).fetchall()
    ev_rows = c.execute("SELECT DISTINCT model, prompt_version FROM events WHERE session_id=? AND status='ok'",
                        (sid,)).fetchall()
    provenance = {"rubric_version": RUBRIC_VERSION,
                  "prompt_versions": sorted({r["prompt_version"] for r in ev_rows if r["prompt_version"]}),
                  "models": sorted({r["model"] for r in ev_rows if r["model"]}),
                  "hints_used": s["hints_used"]}
    comps, scored = [], []
    for name in plan["comps"]:
        mine = [t for t in cand if t["competency"] == name]
        if not mine:
            comps.append({"name": name, "score": None, "uncertainty": "not assessed", "evidence": [],
                          "advice": "Not enough evidence: no answer was submitted for this area. "
                                    + plan["hints"][name]})
            continue
        avg = sum(t["signal"] for t in mine) / len(mine)
        score = round(avg * 5, 1)
        scored.append(score)
        top = sorted(mine, key=lambda t: -t["signal"])[:2]
        if score >= 4:
            adv = "Strong signal. Keep quantifying impact and be ready for deeper follow-ups."
        elif score >= 3:
            adv = "Solid base. Add specifics: concrete examples, metrics and trade-offs."
        else:
            adv = "Answers were thin. Structure them (context, approach, result). " + plan["hints"][name]
        comps.append({"name": name, "score": score,
                      "uncertainty": "high" if len(mine) == 1 else "medium" if len(mine) == 2 else "low",
                      "answers": len(mine),
                      "evidence": [_evidence(t) for t in top],
                      "advice": adv})
    overall = round(sum(scored) / len(scored), 1) if scored else None
    if len(scored) < 2 or len(cand) < 3 or overall is None:
        label = "Insufficient evidence"
    else:
        label = "Strong" if overall >= 4 else "Solid" if overall >= 3 else "Developing" if overall >= 2 else "Needs work"
    summary = (f"{s['level']} {s['role']} {s['round_type']} interview: {len(cand)} scored answers across "
               f"{len(scored)} of {len(plan['comps'])} competencies.")
    if overall is not None:
        summary += f" Average signal {overall}/5."
    summary += " Scores are rough practice heuristics based on answer content, not a hiring decision."
    return {"label": label, "summary": summary, "overall": overall, "competencies": comps,
            "role": s["role"], "level": s["level"], "round_type": s["round_type"],
            "answers_scored": len(cand), "hints_used": s["hints_used"],
            "rubric_version": RUBRIC_VERSION, "provenance": provenance,
            "duration_seconds": int((s["ended_at"] or time.time()) - s["started_at"])}


def _pdf_escape(t: str) -> str:
    return t.encode("latin-1", "replace").decode("latin-1").replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def render_pdf(report: dict) -> bytes:
    lines = [(True, "Mock Interview Report"), (False, f"{report['level']} {report['role']} - {report['round_type']}"),
             (False, ""), (True, f"Result: {report['label']}")]
    for ln in textwrap.wrap(report["summary"], 90):
        lines.append((False, ln))
    prov = report.get("provenance") or {}
    rubric = report.get("rubric_version") or prov.get("rubric_version") or "unrecorded"
    prompts = ", ".join(prov.get("prompt_versions") or []) or "unrecorded"
    lines += [(False, f"Rubric version: {rubric}"), (False, f"Prompt version: {prompts}"[:110]),
              (False, f"Hints used: {report.get('hints_used', prov.get('hints_used', 0))}")]
    for comp in report["competencies"]:
        lines += [(False, ""), (True, f"{comp['name']}: " + ("n/a" if comp["score"] is None else f"{comp['score']}/5")
                                + f" (uncertainty: {comp['uncertainty']})")]
        for ev in comp["evidence"]:
            # Presentation only: the API keeps the verbatim slice; here whitespace is collapsed for layout.
            shown = " ".join(str(ev.get("quote", "")).split()) + ("..." if ev.get("truncated") else "")
            ref = f"turn {ev['seq']}" if ev.get("seq") is not None else f"turn id {ev.get('turn_id')}"
            label = f"Evidence ({ref}{', code' if ev.get('kind') == 'code' else ''})"
            for i, ln in enumerate(textwrap.wrap(f'{label}: "{shown}"', 88)):
                lines.append((False, ("  " if i == 0 else "    ") + ln))
        for ln in textwrap.wrap("Advice: " + comp["advice"], 88):
            lines.append((False, "  " + ln))
    pages = [lines[i:i + 50] for i in range(0, len(lines), 50)] or [[]]
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    kids = []
    for pg in pages:
        ops = ["BT", "/F1 10 Tf", "13 TL", "50 800 Td"]
        for bold, ln in pg:
            ops.append(f"/{'F2' if bold else 'F1'} 10 Tf ({_pdf_escape(ln)}) '")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        cid = len(objs)
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents %d 0 R "
                    b"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>" % cid)
        kids.append(len(objs))
    objs[1] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (len(kids), b" ".join(b"%d 0 R" % k for k in kids))
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for o in offs:
        out += b"%010d 00000 n \n" % o
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


# ---------------------------------------------------------------- uploads
def _extract(ext: str, data: bytes) -> str:
    if ext in (".txt", ".md"):
        if b"\x00" in data:
            raise err(415, "bad_file", "Not a text file")
        return data.decode("utf-8", errors="replace")
    if ext == ".pdf":
        if not data.startswith(b"%PDF"):
            raise err(415, "bad_file", "Not a PDF file")
        try:
            from pypdf import PdfReader
        except ImportError:
            raise err(501, "pdf_unavailable", "PDF support is not installed")
        try:
            rd = PdfReader(io.BytesIO(data))
            if rd.is_encrypted:
                raise err(422, "encrypted", "Encrypted PDFs are not supported")
            parts = []
            for p in rd.pages[:MAX_PDF_PAGES]:
                parts.append(p.extract_text() or "")
                if sum(map(len, parts)) > MAX_TEXT * 2:
                    break
            return "\n".join(parts)
        except HTTPException:
            raise
        except Exception:
            raise err(422, "bad_file", "Could not read the PDF")
    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                info = z.getinfo("word/document.xml")
                if info.file_size > MAX_DOCX_XML:
                    raise err(413, "too_large", "Document is too large")
                with z.open(info) as f:
                    xml = f.read(MAX_DOCX_XML + 1)
        except HTTPException:
            raise
        except Exception:
            raise err(422, "bad_file", "Could not read the DOCX")
        if len(xml) > MAX_DOCX_XML or b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
            raise err(422, "bad_file", "Unsupported DOCX content")
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            raise err(422, "bad_file", "Could not read the DOCX")
        w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        paras = ["".join(t.text or "" for t in p.iter(w + "t")) for p in root.iter(w + "p")]
        return "\n".join(paras)
    raise err(415, "unsupported_type", "Use a PDF, DOCX or TXT file")


# ---------------------------------------------------------------- app
app = FastAPI(title="Mock Interviewer", docs_url=None, redoc_url=None, openapi_url=None)

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _allowed_hosts() -> set:
    extra = {h.strip().lower() for h in os.environ.get("INTERVIEW_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return _LOCAL_HOSTS | extra


@app.middleware("http")
async def local_only(request: Request, call_next):
    host_header = request.headers.get("host", "")
    try:
        hostname = (urlparse("//" + host_header).hostname or "").lower()
    except ValueError:
        hostname = ""
    if hostname not in _allowed_hosts():
        return JSONResponse({"detail": {"code": "bad_host", "message": "Host not allowed"}}, status_code=403)
    origin = request.headers.get("origin")
    if origin is not None:
        extra = {o.strip().lower() for o in os.environ.get("INTERVIEW_ALLOWED_ORIGINS", "").split(",") if o.strip()}
        same = origin.lower() == "http://" + host_header.lower() or origin.lower() == "https://" + host_header.lower()
        if not (same or origin.lower() in extra):
            return JSONResponse({"detail": {"code": "bad_origin", "message": "Origin not allowed"}}, status_code=403)
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Cache-Control", "no-store")
    return resp


@app.get("/api/models")
def list_models():
    return {"models": list(providers.models())}


@app.post("/api/preview")
async def preview(request: Request, filename: str = Query("", max_length=255)):
    ext = Path(filename).suffix.lower()
    if ext not in (".pdf", ".docx", ".txt", ".md"):
        raise err(415, "unsupported_type", "Use a PDF, DOCX or TXT file")
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_UPLOAD:
        raise err(413, "too_large", "File exceeds 2 MB")
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > MAX_UPLOAD:
            raise err(413, "too_large", "File exceeds 2 MB")
    if not buf:
        raise err(422, "empty_file", "File is empty")
    text = (await run_in_threadpool(_extract, ext, bytes(buf))).replace("\x00", "").strip()
    return {"text": text[:MAX_TEXT], "truncated": len(text) > MAX_TEXT}


@app.post("/api/sessions", status_code=201)
def create_session(body: SessionIn):
    if body.model not in list(providers.models()):
        raise err(422, "unknown_model", "Unknown model")
    sid = uuid.uuid4().hex
    now = time.time()
    plan = build_plan(body.role, body.level, body.round_type)
    persona = PERSONA_BY_ROLE[body.role]
    with tx() as c:
        c.execute("INSERT INTO sessions(id,status,persona,role,level,round_type,target_minutes,resume,jd,model,plan,"
                  "created_at,started_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (sid, "active", persona, body.role, body.level, body.round_type, body.target_minutes,
                   body.resume.strip(), body.jd.strip(), body.model, json.dumps(plan), now, now))
    try:
        _generate(sid, None)  # opening question; failure is logged and the session stays usable
    except HTTPException:
        pass
    with db() as c:
        return _session_json(c, sid)


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    with db() as c:
        return _session_json(c, sid)


def _sse(name: str, data) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/sessions/{sid}/turns")
def post_turn(sid: str, body: TurnIn, request: Request):
    if "text/event-stream" in request.headers.get("accept", ""):
        return StreamingResponse(_turn_stream(sid, body), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    with session_lock(sid):
        if _submit(sid, body) == "generate":
            _generate(sid, body.request_id)
    with db() as c:
        return _session_json(c, sid)


_STREAM_QUEUE_MAX = 64
_END = object()


def _reply_text(sid: str, request_id: str) -> Optional[str]:
    with db() as c:
        r = c.execute("SELECT t.text FROM requests q JOIN turns t ON t.id=q.reply_turn_id "
                      "WHERE q.session_id=? AND q.request_id=?", (sid, request_id)).fetchone()
    return r["text"] if r else None


def _chunks(text: str, per: int = 4):
    words = re.findall(r"\S+\s*", text)
    for i in range(0, len(words), per):
        yield "".join(words[i:i + per])


def _turn_stream(sid: str, body: TurnIn):
    """Run submit+generate in a worker thread (under the session lock); forward provider deltas as they arrive.

    The queue is bounded, so a slow client applies backpressure to the provider. If the client disconnects the
    worker still finishes and persists the reply (replay with the same request_id recovers it).
    """
    q: queue.Queue = queue.Queue(maxsize=_STREAM_QUEUE_MAX)
    cancelled = threading.Event()
    sent = {"n": 0}

    def put(item) -> None:
        while not cancelled.is_set():
            try:
                q.put(item, timeout=0.25)
                return
            except queue.Full:
                continue

    def on_delta(piece) -> None:
        if isinstance(piece, str) and piece:
            sent["n"] += 1
            put(("delta", {"text": piece}))

    def work() -> None:
        try:
            with session_lock(sid):
                state = _submit(sid, body)
                with db() as c:
                    put(("session", _session_json(c, sid)))
                if state == "generate":
                    _generate(sid, body.request_id, on_delta)
            with db() as c:
                sess = _session_json(c, sid)
            if sent["n"] == 0:  # provider gave no deltas: replay the stored reply once
                reply = _reply_text(sid, body.request_id)
                for piece in _chunks(reply or ""):
                    put(("delta", {"text": piece}))
            put(("done", sess))
        except HTTPException as e:
            put(("error", e.detail))
        except Exception:
            put(("error", {"code": "internal", "message": "Unexpected error"}))
        finally:
            put((None, _END))

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    try:
        while True:
            try:
                name, data = q.get(timeout=1.0)
            except queue.Empty:
                if not worker.is_alive() and q.empty():
                    return
                continue
            if data is _END:
                return
            yield _sse(name, data)
    finally:
        cancelled.set()


@app.post("/api/sessions/{sid}/finish")
def finish(sid: str):
    with session_lock(sid):
        with tx() as c:
            s = c.execute("SELECT status FROM sessions WHERE id=?", (sid,)).fetchone()
            if not s:
                raise err(404, "not_found", "Session not found")
            if s["status"] == "active":
                c.execute("UPDATE sessions SET status='completed', ended_at=? WHERE id=?", (time.time(), sid))
                rep = build_report(c, sid)
                c.execute("UPDATE sessions SET report=? WHERE id=?", (json.dumps(rep), sid))
    with db() as c:
        return _session_json(c, sid)


def _final_report(sid: str) -> dict:
    with db() as c:
        s = c.execute("SELECT status,report FROM sessions WHERE id=?", (sid,)).fetchone()
        if not s:
            raise err(404, "not_found", "Session not found")
        if s["status"] != "completed" or not s["report"]:
            raise err(409, "not_finished", "Report is available after the session is finished")
        return json.loads(s["report"])


@app.get("/api/sessions/{sid}/report")
def report(sid: str):
    return _final_report(sid)


@app.get("/api/sessions/{sid}/report.pdf")
def report_pdf(sid: str):
    data = render_pdf(_final_report(sid))
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="interview-report.pdf"'})


@app.get("/api/sessions/{sid}/usage")
def usage(sid: str):
    with db() as c:
        if not c.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
            raise err(404, "not_found", "Session not found")
        rows = c.execute("SELECT id,turn_id,request_id,model,provider,ttft_ms,latency_ms,input_tokens,output_tokens,"
                         "cost_usd,status,error,action,created_at,model_version,prompt_version FROM events "
                         "WHERE session_id=? ORDER BY id", (sid,)).fetchall()
    unknown = any(r["cost_usd"] is None for r in rows)  # error events carry no cost, so they make it unknown
    return {"events": [dict(r) for r in rows],
            "total_cost_usd": None if unknown else round(sum(r["cost_usd"] for r in rows), 6)}


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    with tx() as c:
        cur = c.execute("DELETE FROM sessions WHERE id=?", (sid,))  # cascades to turns/requests/events
        if cur.rowcount == 0:
            raise err(404, "not_found", "Session not found")
    return {"deleted": True}


_dist = ROOT / "frontend" / "dist"
if _dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_dist), html=True), name="frontend")
