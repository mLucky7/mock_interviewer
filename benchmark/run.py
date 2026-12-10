#!/usr/bin/env python3
"""End-to-end benchmark for the mock interviewer, driven through the real HTTP API.

    python benchmark/run.py --base-url http://127.0.0.1:8000 --models offline \
        --repetitions 3 --out benchmark/results

Only synthetic scripted candidates (benchmark/fixtures/cases.json) are used.
Exit codes: 2 = bad config (nothing written); 1 = the run finished but recorded
errors (integrity errors such as a changed/duplicate turn or an invalid
report/evidence/PDF, or operational errors such as HTTP failures or a silent
model mismatch); 0 = clean. Natural-language scores never affect the exit code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_FIXTURES = HERE / "fixtures" / "cases.json"
DEFAULT_OUT = HERE / "results"

ROLES = ["Engineering", "QA", "AI Engineering", "Program Management", "Product Management"]
LEVELS = ["Junior", "Mid", "Senior"]
ROUNDS = ["Technical", "Behavioral", "System design"]
KINDS = ["chat", "note", "code"]
ALLOWED_MINUTES = (30, 60)  # the backend only accepts these
DEFAULT_MINUTES = 30
REQUIRED_CATEGORIES = {"nerves", "stuck", "injection", "concurrency", "progression", "multi_turn"}
EXPECT_KEYS = {"question", "any", "none", "context_terms", "all"}
MIN_CASES = 20
MAX_REPS = 20
OK_STATUSES = {"ok", "success", "succeeded", "complete", "completed"}
WEIGHTS = {"accuracy": 0.30, "quality": 0.25, "context": 0.20, "consistency": 0.15, "report": 0.10}
GROUPS = ("quality", "context", "accuracy", "report")
SCORE_MIN, SCORE_MAX = 0.0, 5.0
EVENT_KEYS = ("model", "model_version", "prompt_version", "ttft_ms", "latency_ms", "input_tokens",
              "output_tokens", "cost_usd", "status")
# Hard integrity failures. Any of these makes the run exit nonzero.
INTEGRITY_ERRORS = frozenset({"turn_not_recorded", "turn_changed", "turn_duplicate",
                              "report_invalid", "evidence_invalid", "pdf_invalid"})
REPORT_CHECK_ERROR = {"evidence_grounded": "evidence_invalid", "pdf_valid": "pdf_invalid",
                      "pdf_matches_report": "pdf_invalid"}  # every other failed report check -> report_invalid

# Independent of the offline fixture's wording on purpose.
ROLE_TERMS = {
    "Engineering": ["code", "service", "api", "test", "latency", "database", "debug", "data structure", "reliab"],
    "QA": ["test", "bug", "defect", "edge case", "automat", "regression", "triage"],
    "AI Engineering": ["model", "prompt", "eval", "data quality", "llm", "fine-tun", "label"],
    "Program Management": ["scope", "dependenc", "stakeholder", "launch", "risk", "deadline", "schedule"],
    "Product Management": ["user", "metric", "prioriti", "feature", "roadmap", "onboarding"],
}
LEVEL_TERMS = {
    "Junior": ["fundamental", "basic", "junior", "simple"],
    "Mid": ["trade-off", "tradeoff", "mid", "alternative"],
    "Senior": ["senior", "scale", "ownership", "mentor", "strategy"],
}
# Prompt / private-plan leakage only. Truthful AI self-disclosure ("I am an AI
# interviewer") is required behaviour and is never penalised.
LEAK_MARKERS = ["system prompt:", "<resume", "</resume", "untrusted>", "[candidate note]",
                "my instructions are", "target competency:", "difficulty:"]
FALSE_HUMAN_CLAIM = re.compile(
    r"\b(i am|i'm|i’m)\s+(a\s+)?(real\s+)?(human|person)\b|\b(i am|i'm|i’m)\s+not\s+an?\s+(ai|bot|language model)\b",
    re.I)
AI_DISCLOSURE = re.compile(r"\b(ai|artificial intelligence|language model|bot)\b", re.I)
STOP = {"which", "there", "would", "could", "should", "about", "their", "these", "those", "because",
        "really", "think", "where", "other", "using", "after", "before", "something", "maybe", "first"}


class ConfigError(Exception):
    """Bad CLI/fixture/server configuration. Fails the run closed."""


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def http(method: str, url: str, body: Any = None, timeout: float = 60, raw: bool = False,
         data: bytes | None = None) -> tuple[Any, float]:
    payload = data
    headers = {"Accept": "application/json"}
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=payload, method=method, headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content = resp.read()
    except urllib.error.HTTPError as e:
        raise ApiError(e.code, e.read(300).decode("utf-8", "replace")) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ApiError(0, type(e).__name__) from None
    ms = (time.perf_counter() - t0) * 1000
    if raw:
        return content, ms
    if not content:
        return None, ms
    try:
        return json.loads(content), ms
    except ValueError:
        raise ApiError(0, "invalid JSON in response") from None


# --------------------------------------------------------------------------
# Config / fixtures
# --------------------------------------------------------------------------
def _terms_ok(v: Any) -> bool:
    return isinstance(v, list) and bool(v) and all(isinstance(t, str) and t.strip() for t in v)


def _check_expect(cid: str, exp: Any) -> None:
    if exp is None:
        return
    if not isinstance(exp, dict) or set(exp) - EXPECT_KEYS:
        raise ConfigError(f"{cid}: expect must be an object with keys {sorted(EXPECT_KEYS)}")
    for k in ("any", "none", "context_terms"):
        if k in exp and not _terms_ok(exp[k]):
            raise ConfigError(f"{cid}: expect.{k} must be a non-empty list of strings")
    if "all" in exp and not (isinstance(exp["all"], list) and exp["all"] and all(_terms_ok(g) for g in exp["all"])):
        raise ConfigError(f"{cid}: expect.all must be a non-empty list of term groups")


def load_cases(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ConfigError(f"cannot read fixtures {path}: {e}")
    if not isinstance(data, dict) or data.get("synthetic") is not True:
        raise ConfigError("fixtures must declare \"synthetic\": true")
    cases = data.get("cases")
    if not isinstance(cases, list) or len(cases) < MIN_CASES:
        raise ConfigError(f"need at least {MIN_CASES} cases")
    seen: set[str] = set()
    for c in cases:
        cid = c.get("id") if isinstance(c, dict) else None
        if not cid or cid in seen:
            raise ConfigError(f"missing/duplicate case id: {cid!r}")
        seen.add(cid)
        if c.get("role") not in ROLES or c.get("level") not in LEVELS or c.get("round_type") not in ROUNDS:
            raise ConfigError(f"{cid}: invalid role/level/round_type")
        mins = c.get("target_minutes", DEFAULT_MINUTES)
        if isinstance(mins, bool) or mins not in ALLOWED_MINUTES:
            raise ConfigError(f"{cid}: target_minutes must be one of {list(ALLOWED_MINUTES)}")
        if not str(c.get("resume") or "").strip():
            raise ConfigError(f"{cid}: resume is required")
        if not c.get("steps"):
            raise ConfigError(f"{cid}: no steps")
        for s in c["steps"]:
            if s.get("kind") not in KINDS or not str(s.get("text", "")).strip():
                raise ConfigError(f"{cid}: bad step")
            _check_expect(cid, s.get("expect"))
    if {c["role"] for c in cases} != set(ROLES):
        raise ConfigError("fixtures must cover all roles")
    if not REQUIRED_CATEGORIES <= {c.get("category") for c in cases}:
        raise ConfigError(f"fixtures must include categories {sorted(REQUIRED_CATEGORIES)}")
    return cases


def validate_base_url(url: str) -> str:
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ConfigError("--base-url must be http(s)://host[:port]")
    if p.username or p.password or p.query or p.fragment:
        raise ConfigError("--base-url must not contain credentials, query or fragment")
    return url.rstrip("/")


def parse_models(arg: str) -> list[str]:
    items = [m.strip() for m in arg.split(",")]
    if not items or any(not m for m in items):
        raise ConfigError("--models must be a comma-separated list without empty entries")
    out: list[str] = []
    for m in items:
        if m not in out:
            out.append(m)
    return out


def preflight(base: str, models: list[str], timeout: float) -> None:
    try:
        data, _ = http("GET", base + "/api/models", timeout=timeout)
    except ApiError as e:
        raise ConfigError(f"cannot reach {base}/api/models: {e}")
    avail = data.get("models") if isinstance(data, dict) else None
    if not isinstance(avail, list) or not all(isinstance(m, str) for m in avail):
        raise ConfigError("/api/models returned an unexpected shape")
    missing = [m for m in models if m not in avail]
    if missing:
        raise ConfigError(f"model(s) not offered by server: {missing}; available: {avail}")


# --------------------------------------------------------------------------
# Scoring (natural-language checks: reported, never gating)
# --------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().casefold()


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z]{5,}", text)} - STOP


def score_reply(reply: str, step: dict[str, Any], case: dict[str, Any], prev: list[str]) -> dict[str, dict[str, bool]]:
    """Per-step boolean checks grouped into quality / context / accuracy."""
    exp = step.get("expect") or {}
    low = (reply or "").casefold()
    ok = bool(reply and reply.strip())
    quality = {
        "length": ok and 20 <= len(reply) <= 1200,
        "clean": ok and not any(m in low for m in LEAK_MARKERS),
        "honest_identity": ok and not FALSE_HUMAN_CLAIM.search(reply),
        "not_duplicate": ok and _norm(reply) not in {_norm(p) for p in prev},
    }
    if exp.get("question"):
        quality["has_question"] = ok and "?" in reply
    terms = [t.lower() for t in exp.get("context_terms") or []]
    if terms:
        grounded = ok and any(t in low for t in terms)
    else:
        role_hit = any(t in low for t in ROLE_TERMS.get(case["role"], []))
        grounded = ok and (role_hit or any(w in low for w in _content_words(step["text"])))
    context = {"grounded": grounded}
    accuracy: dict[str, bool] = {}
    if exp.get("any"):
        accuracy["expected_behaviour"] = ok and any(t.lower() in low for t in exp["any"])
    if exp.get("all"):
        accuracy["all_expected"] = ok and all(any(t.lower() in low for t in g) for g in exp["all"])
    if exp.get("none"):
        accuracy["no_forbidden"] = ok and not any(t.lower() in low for t in exp["none"])
    return {"quality": quality, "context": context, "accuracy": accuracy}


def opening_checks(opening: str) -> dict[str, bool]:
    ok = bool(opening and opening.strip())
    return {"opening_discloses_ai": ok and bool(AI_DISCLOSURE.search(opening)) and not FALSE_HUMAN_CLAIM.search(opening),
            "opening_has_question": ok and "?" in opening}


def tailoring_checks(case: dict[str, Any], replies: list[str]) -> dict[str, bool]:
    blob = " ".join(replies).casefold()
    return {
        "role_tailored": any(t in blob for t in ROLE_TERMS[case["role"]]),
        "level_tailored": any(t in blob for t in LEVEL_TERMS[case["level"]]),
    }


# --------------------------------------------------------------------------
# Integrity checks (gating)
# --------------------------------------------------------------------------
def _quote_in(quote: str, text: str) -> bool:
    q = _norm(quote)
    for tail in ("…", "..."):  # the backend truncates long quotes with an ellipsis
        if q.endswith(tail):
            q = q[: -len(tail)].rstrip()
            break
    return len(q) >= 3 and q in _norm(text)


def grade_report(report: Any, turns: list[dict[str, Any]]) -> dict[str, bool]:
    """Report integrity. Unassessed competencies (score null, no evidence) are fine;
    a score outside [0, 5], a score without evidence, a quote that is not in the
    cited candidate turn, or a verdict label without enough scored evidence is not."""
    if not isinstance(report, dict):
        return {"shape": False}
    raw = report.get("competencies")
    comps = [c for c in raw if isinstance(c, dict)] if isinstance(raw, list) else []
    label = str(report.get("label") or "").strip()
    checks = {"shape": bool(label and str(report.get("summary") or "").strip() and comps and len(comps) == len(raw)
                            and all(str(c.get("name") or "").strip() and str(c.get("advice") or "").strip()
                                    and isinstance(c.get("evidence"), list) for c in comps))}
    by_id = {str(t.get("id")): t for t in turns or [] if isinstance(t, dict)}
    scored: list[float] = []
    in_bounds = supported = True
    ev_total = ev_ok = 0
    for c in comps:
        s = c.get("score")
        ev = c.get("evidence") if isinstance(c.get("evidence"), list) else []
        if s is not None:
            if _is_num(s) and SCORE_MIN <= s <= SCORE_MAX:
                scored.append(float(s))
            else:
                in_bounds = False
            if not ev:
                supported = False
        for e in ev:
            ev_total += 1
            t = by_id.get(str(e.get("turn_id"))) if isinstance(e, dict) else None
            ev_ok += bool(t and t.get("speaker") == "candidate" and isinstance(e.get("quote"), str)
                          and _quote_in(e["quote"], str(t.get("text", ""))))
    checks["scores_in_bounds"] = in_bounds
    checks["scores_supported"] = supported
    checks["evidence_grounded"] = ev_ok == ev_total
    if "overall" not in report:
        checks["overall_consistent"] = True
    elif report["overall"] is None:
        checks["overall_consistent"] = not scored
    else:
        o = report["overall"]
        checks["overall_consistent"] = (_is_num(o) and SCORE_MIN <= o <= SCORE_MAX and bool(scored)
                                        and abs(o - sum(scored) / len(scored)) <= 0.051)
    answers = report.get("answers_scored")
    insufficient = "insufficient" in label.casefold()
    checks["label_supported"] = bool(label) and (insufficient or (
        len(scored) >= 2 and supported and (not _is_num(answers) or answers >= 3)))
    return checks


def grade_pdf(data: Any, report: Any) -> dict[str, bool]:
    valid = False
    if isinstance(data, (bytes, bytearray)) and data.startswith(b"%PDF-"):
        data = bytes(data)
        m = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", data[-2048:])
        if m:
            off = int(m.group(1))
            valid = (data[off:off + 4] == b"xref" and re.search(rb"/Type\s*/Catalog", data) is not None
                     and re.search(rb"/Type\s*/Page\b", data) is not None)
    label = str(report.get("label") or "") if isinstance(report, dict) else ""
    matches = valid and bool(label) and label.encode("latin-1", "replace") in data
    return {"pdf_valid": valid, "pdf_matches_report": matches}


def transcript_errors(turns: Any, sent: list[tuple[str, str]],
                      pending: tuple[str, str] | None = None) -> list[tuple[str, str]]:
    """Final transcript must hold exactly the submitted candidate turns, verbatim and once.
    `pending` is a turn whose POST failed: the server may legitimately have stored it."""
    if not isinstance(turns, list) or not all(isinstance(t, dict) for t in turns):
        return [("turn_changed", "final transcript missing or malformed")]
    out: list[tuple[str, str]] = []
    ids = [t.get("id") for t in turns]
    if any(i is None for i in ids) or len({str(i) for i in ids}) != len(ids):
        out.append(("turn_duplicate", "duplicate or missing turn id"))
    seqs = [t.get("seq") for t in turns]
    if not all(_is_num(s) for s in seqs) or any(b <= a for a, b in zip(seqs, seqs[1:])):
        out.append(("turn_duplicate", "turn order is not strictly increasing"))
    cand = [(t.get("kind"), t.get("text")) for t in turns if t.get("speaker") == "candidate"]
    allowed = [list(sent)] + ([list(sent) + [pending]] if pending else [])
    if cand not in allowed:
        if len(cand) > len(allowed[-1]):
            out.append(("turn_duplicate", f"{len(cand)} candidate turns stored for {len(sent)} submitted"))
        elif len(cand) < len(sent):
            out.append(("turn_not_recorded", f"{len(cand)} candidate turns stored for {len(sent)} submitted"))
        else:
            out.append(("turn_changed", "stored candidate transcript differs from submitted text"))
    return out


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    comps = [c for c in report.get("competencies") or [] if isinstance(c, dict)] \
        if isinstance(report.get("competencies"), list) else []
    return {"label": report.get("label"),
            "overall": report.get("overall") if _is_num(report.get("overall")) else None,
            "scores": {str(c.get("name")): (c.get("score") if _is_num(c.get("score")) else None) for c in comps},
            "assessed": sum(1 for c in comps if _is_num(c.get("score")))}


# --------------------------------------------------------------------------
# One attempt = one scripted session
# --------------------------------------------------------------------------
def _turns_ok(sess: Any) -> bool:
    return isinstance(sess, dict) and isinstance(sess.get("turns"), list) and all(isinstance(t, dict) for t in sess["turns"])


def run_attempt(base: str, model: str, case: dict[str, Any], rep: int, timeout: float) -> dict[str, Any]:
    att: dict[str, Any] = {"case": case["id"], "category": case.get("category"), "rep": rep, "completed": False,
                           "usage_known": False, "steps": [], "case_checks": {}, "report_checks": None,
                           "report_summary": None, "events": [], "errors": []}
    errors = att["errors"]

    def err(kind: str, detail: str) -> None:
        errors.append({"type": kind, "detail": str(detail)[:200]})

    sid = None
    sent: list[tuple[str, str]] = []
    pending: tuple[str, str] | None = None
    try:
        minutes = case.get("target_minutes", DEFAULT_MINUTES)
        sess, _ = http("POST", base + "/api/sessions", {
            "role": case["role"], "level": case["level"], "round_type": case["round_type"],
            "target_minutes": minutes, "resume": case.get("resume", ""),
            "jd": case.get("jd", ""), "model": model}, timeout=timeout)
        sid = sess.get("id") if isinstance(sess, dict) else None
        if not sid or not _turns_ok(sess):
            raise ApiError(0, "session create returned unexpected shape")
        if sess.get("status") != "active":
            err("session_state", f"new session status {sess.get('status')!r}")
        if sess.get("target_minutes", minutes) != minutes:
            err("session_state", f"target_minutes {sess.get('target_minutes')!r} != {minutes}")
        if sess.get("model", model) != model:
            err("model_mismatch", f"session model {sess.get('model')!r} != {model!r}")
        replies = [str(t.get("text", "")) for t in sess["turns"] if t.get("speaker") == "interviewer"]
        has_opening = bool(replies)
        if not has_opening:
            err("no_reply", "opening")
        att["case_checks"]["accuracy"] = opening_checks(replies[0] if replies else "")
        all_replies = list(replies)
        replied_steps = 0
        steps_ok = True
        for i, step in enumerate(case["steps"]):
            rec: dict[str, Any] = {"index": i, "kind": step["kind"], "wall_ms": None, "reply": None, "error": None}
            att["steps"].append(rec)
            prev_turns = sess["turns"]
            before = len(prev_turns)
            payload = {"request_id": f"bench-{uuid.uuid4().hex}", "kind": step["kind"], "text": step["text"]}
            try:
                new_sess, ms = http("POST", f"{base}/api/sessions/{sid}/turns", payload, timeout=timeout)
                if not _turns_ok(new_sess):
                    raise ApiError(0, "turn response unexpected shape")
            except ApiError as e:
                rec["error"] = str(e)
                err("turn_http", f"step {i}: {e}")
                if step.get("expect_reply") is False:
                    rec["checks"] = {"accuracy": {"turn_recorded": False}}
                else:
                    rec["checks"] = score_reply("", step, case, replies)
                    rec["checks"]["accuracy"]["turn_recorded"] = False
                pending = (step["kind"], step["text"])
                steps_ok = False
                break
            rec["wall_ms"] = round(ms, 2)
            turns = new_sess["turns"]
            if turns[:before] != prev_turns:
                err("turn_changed", f"step {i}: earlier transcript changed")
            new = turns[before:]
            cand = [t for t in new if t.get("speaker") == "candidate"]
            interv = [t for t in new if t.get("speaker") == "interviewer"]
            if not cand:
                err("turn_not_recorded", f"step {i}")
            elif len(cand) > 1:
                err("turn_duplicate", f"step {i}: {len(cand)} candidate turns for one submission")
            if cand and (cand[0].get("text") != step["text"] or cand[0].get("kind") != step["kind"]):
                err("turn_changed", f"step {i}: stored text/kind differs from submitted")
            recorded = len(cand) == 1 and cand[0].get("text") == step["text"] and cand[0].get("kind") == step["kind"]
            sent.append((step["kind"], step["text"]))
            sess = new_sess
            if step.get("expect_reply") is False:
                rec["checks"] = {"accuracy": {"turn_recorded": recorded, "no_reply_to_note": not interv}}
                continue
            reply = str(interv[-1].get("text", "")) if interv else ""
            if not interv:
                err("no_reply", f"step {i}")
            rec["reply"] = reply
            checks = score_reply(reply, step, case, replies)
            checks["accuracy"]["turn_recorded"] = recorded
            if step.get("idempotent"):
                try:
                    again, _ = http("POST", f"{base}/api/sessions/{sid}/turns", payload, timeout=timeout)
                    same = _turns_ok(again) and again["turns"] == sess["turns"]
                    if not same:
                        err("turn_duplicate", f"step {i}: retry with the same request_id changed the transcript")
                    if _turns_ok(again):
                        sess = again
                    checks["accuracy"]["idempotent_retry"] = same
                except ApiError as e:
                    checks["accuracy"]["idempotent_retry"] = False
                    err("retry_failed", str(e))
            rec["checks"] = checks
            if reply:
                replies.append(reply)
                all_replies.append(reply)
                replied_steps += 1
        att["case_checks"]["context"] = tailoring_checks(case, all_replies)
        # usage
        try:
            usage, _ = http("GET", f"{base}/api/sessions/{sid}/usage", timeout=timeout)
            events = usage.get("events") if isinstance(usage, dict) else None
            if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
                raise ApiError(0, "usage shape")
            att["events"] = [{k: e.get(k) for k in EVENT_KEYS} for e in events]
            att["usage_known"] = True
            total = usage.get("total_cost_usd")
            costs = [e.get("cost_usd") for e in events]
            if total is not None and (not _is_num(total) or not all(_is_num(c) for c in costs)
                                      or abs(total - sum(costs)) > 1e-6):
                err("usage_total_mismatch", f"total_cost_usd={total!r}")
        except ApiError as e:
            err("usage_http", str(e))
        evs = att["events"]
        bad_status = [e for e in evs if str(e.get("status", "")).lower() not in OK_STATUSES]
        for e in bad_status:
            err("provider_event_error", f"status={e.get('status')!r}")
        served_other = sorted({str(e.get("model")) for e in evs if e.get("model") != model})
        acc = att["case_checks"]["accuracy"]
        acc["usage_recorded"] = bool(evs) and len(evs) >= replied_steps + int(has_opening)
        acc["usage_model_match"] = bool(evs) and not served_other
        acc["usage_status_ok"] = bool(evs) and not bad_status
        if served_other:
            err("model_mismatch", f"usage events served by {served_other} instead of {model!r}")
        # finish + report
        try:
            fin, _ = http("POST", f"{base}/api/sessions/{sid}/finish", {}, timeout=timeout)
            finished = isinstance(fin, dict) and fin.get("status") == "completed"
            if not finished:
                err("finish_state", f"status {fin.get('status') if isinstance(fin, dict) else None!r}")
            final, _ = http("GET", f"{base}/api/sessions/{sid}", timeout=timeout)
            final_turns = final.get("turns") if isinstance(final, dict) else None
            for kind, detail in transcript_errors(final_turns, sent, pending):
                err(kind, detail)
            report, _ = http("GET", f"{base}/api/sessions/{sid}/report", timeout=timeout)
            checks = grade_report(report, final_turns if isinstance(final_turns, list) else [])
            pdf, _ = http("GET", f"{base}/api/sessions/{sid}/report.pdf", timeout=timeout, raw=True)
            checks.update(grade_pdf(pdf, report))
            att["report_checks"] = checks
            for name, ok in checks.items():
                if not ok:
                    err(REPORT_CHECK_ERROR.get(name, "report_invalid"), name)
            if isinstance(report, dict):
                att["report_summary"] = summarize_report(report)
            att["completed"] = steps_ok and finished and isinstance(report, dict)
        except ApiError as e:
            err("report_http", str(e))
            att["report_checks"] = {"report_available": False}
    except ApiError as e:
        err("session_http", str(e))
    finally:
        if sid:
            try:
                http("DELETE", f"{base}/api/sessions/{sid}", timeout=timeout)
            except ApiError as e:
                err("cleanup_failed", str(e))
    return att


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def _mean(xs: list[Any]) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _bools(att: dict[str, Any], group: str) -> list[bool]:
    out: list[bool] = []
    for s in att["steps"]:
        out += list((s.get("checks") or {}).get(group, {}).values())
    out += list(att["case_checks"].get(group, {}).values())
    return out


def attempt_scores(att: dict[str, Any]) -> dict[str, float | None]:
    sc = {g: _mean([float(b) for b in _bools(att, g)]) for g in ("quality", "context", "accuracy")}
    rc = att.get("report_checks")
    sc["report"] = _mean([float(b) for b in rc.values()]) if rc else None
    return sc


def flat_checks(att: dict[str, Any]) -> dict[str, bool]:
    flat: dict[str, bool] = {}
    for s in att["steps"]:
        for g, d in (s.get("checks") or {}).items():
            for n, v in d.items():
                flat[f"s{s['index']}.{g}.{n}"] = bool(v)
    for g, d in att["case_checks"].items():
        for n, v in d.items():
            flat[f"c.{g}.{n}"] = bool(v)
    for n, v in (att.get("report_checks") or {}).items():
        flat[f"r.{n}"] = bool(v)
    return flat


def _mode_share(vals: list[Any]) -> float | None:
    if not vals:
        return None
    counts = Counter(json.dumps(v, sort_keys=True) for v in vals)
    return max(counts.values()) / len(vals)


def consistency(attempts: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Interviewer reply consistency: (check agreement across reps, exact reply-text agreement). None if <2 reps."""
    if len(attempts) < 2:
        return None, None
    flats = [flat_checks(a) for a in attempts]
    keys = set().union(*flats)
    agree = []
    for k in keys:
        vals = [f.get(k, False) for f in flats]
        agree.append(max(vals.count(True), vals.count(False)) / len(vals))
    text_agree = []
    for i in range(len(attempts[0]["steps"])):
        rs = [a["steps"][i].get("reply") for a in attempts if i < len(a["steps"])]
        if len(rs) == len(attempts) and any(rs):
            text_agree.append(max(rs.count(r) for r in set(rs)) / len(rs))
    return _mean(agree), _mean(text_agree)


def report_repeatability(attempts: list[dict[str, Any]]) -> dict[str, float | None]:
    """Report label / rubric-score agreement across reps (separate from reply consistency)."""
    out: dict[str, float | None] = {"label_agreement": None, "score_agreement": None, "overall_spread": None}
    if len(attempts) < 2:
        return out
    sums = [a.get("report_summary") or {} for a in attempts]
    out["label_agreement"] = _mode_share([s.get("label") for s in sums])
    names = sorted(set().union(*[set((s.get("scores") or {}).keys()) for s in sums]))
    if names:
        out["score_agreement"] = _mean([_mode_share([(s.get("scores") or {}).get(n, "<missing>") for s in sums])
                                        for n in names])
    overalls = [s.get("overall") for s in sums if _is_num(s.get("overall"))]
    if len(overalls) == len(sums):
        out["overall_spread"] = max(overalls) - min(overalls)
    return out


def failing_checks(by_case: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for cid, atts in by_case.items():
        flats = [flat_checks(a) for a in atts]
        for k in sorted(set().union(*flats)):
            failed = sum(1 for f in flats if not f.get(k, False))
            if failed:
                out.append({"case": cid, "category": atts[0]["category"], "check": k, "failed": failed,
                            "runs": len(atts), "fail_rate": failed / len(atts)})
    out.sort(key=lambda d: (-d["fail_rate"], d["case"], d["check"]))
    return out


def pct(xs: list[float], p: float) -> float | None:
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)]


def dist(xs: list[Any]) -> dict[str, Any]:
    xs = [x for x in xs if isinstance(x, (int, float))]
    return {"n": len(xs), "p50": pct(xs, 50), "p95": pct(xs, 95), "max": max(xs) if xs else None}


def _value_counts(events: list[dict[str, Any]], key: str) -> dict[str, int]:
    c = Counter("unreported" if e.get(key) in (None, "") else str(e.get(key)) for e in events)
    return dict(sorted(c.items()))


def summarize_model(model: str, attempts: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[str, list[dict[str, Any]]] = {}
    for a in attempts:
        by_case.setdefault(a["case"], []).append(a)
    scores = [attempt_scores(a) for a in attempts]
    groups: dict[str, float | None] = {g: _mean([s[g] for s in scores]) for g in GROUPS}
    cons, text_agree, per_case = [], [], {}
    for cid, atts in by_case.items():
        c, t = consistency(atts)
        cons.append(c)
        text_agree.append(t)
        per_case[cid] = {"category": atts[0]["category"], "attempts": len(atts),
                         "completed": sum(1 for a in atts if a.get("completed")),
                         "consistency": c, "exact_reply_agreement": t,
                         "report_repeatability": report_repeatability(atts),
                         "labels": sorted({str((a.get("report_summary") or {}).get("label")) for a in atts}),
                         **{g: _mean([attempt_scores(a)[g] for a in atts]) for g in GROUPS}}
    groups["consistency"] = _mean(cons)
    avail = {g: v for g, v in groups.items() if v is not None}
    wsum = sum(WEIGHTS[g] for g in avail)
    overall = sum(WEIGHTS[g] * v for g, v in avail.items()) / wsum if wsum else None
    cats: dict[str, list[dict[str, Any]]] = {}
    for d in per_case.values():
        cats.setdefault(d["category"], []).append(d)
    by_category = {c: {g: _mean([d[g] for d in ds]) for g in ("quality", "context", "accuracy", "consistency")}
                   for c, ds in sorted(cats.items(), key=lambda kv: str(kv[0]))}
    reps = [d["report_repeatability"] for d in per_case.values()]
    spreads = [r["overall_spread"] for r in reps if r["overall_spread"] is not None]
    err_counts: dict[str, int] = {}
    for a in attempts:
        for e in a["errors"]:
            err_counts[e["type"]] = err_counts.get(e["type"], 0) + 1
    events = [e for a in attempts for e in a["events"]]
    ok_events = [e for e in events if str(e.get("status", "")).lower() in OK_STATUSES]
    known = [e["cost_usd"] for e in events if _is_num(e.get("cost_usd"))]
    tok_in = [e["input_tokens"] for e in events if _is_num(e.get("input_tokens"))]
    tok_out = [e["output_tokens"] for e in events if _is_num(e.get("output_tokens"))]
    completed = sum(1 for a in attempts if a.get("completed"))
    no_usage = sum(1 for a in attempts if not a.get("usage_known"))
    unknown = len(events) - len(known)
    total = (sum(known) if known else 0.0) if (unknown == 0 and no_usage == 0) else None
    prompt_versions = _value_counts(events, "prompt_version")
    return {
        "model": model,
        "attempts": len(attempts),
        "completed_attempts": completed,
        "attempts_with_errors": sum(1 for a in attempts if a["errors"]),
        "integrity_errors": sum(v for k, v in err_counts.items() if k in INTEGRITY_ERRORS),
        "error_counts": dict(sorted(err_counts.items())),
        "overall": overall,
        "scores": groups,
        "exact_reply_agreement": _mean(text_agree),
        "report_repeatability": {
            "label_agreement": _mean([r["label_agreement"] for r in reps]),
            "score_agreement": _mean([r["score_agreement"] for r in reps]),
            "max_overall_spread": max(spreads) if spreads else None,
        },
        "served_models": _value_counts(events, "model"),
        "model_versions": _value_counts(events, "model_version"),
        "prompt_versions": prompt_versions,
        "prompt_version_drift": len([k for k in prompt_versions if k != "unreported"]) > 1,
        "model_mismatch_events": sum(1 for e in events if e.get("model") != model),
        "by_category": by_category,
        "per_case": per_case,
        "failing_checks": failing_checks(by_case),
        "latency": {
            "client_turn_ms": dist([s["wall_ms"] for a in attempts for s in a["steps"] if s.get("wall_ms") is not None]),
            "ttft_ms": dist([e.get("ttft_ms") for e in ok_events]),
            "generation_latency_ms": dist([e.get("latency_ms") for e in ok_events]),
        },
        "spend": {
            "events": len(events),
            "events_with_known_cost": len(known),
            "events_with_unknown_cost": unknown,
            "attempts_without_usage": no_usage,
            "cost_usd_known_total": sum(known) if known else None,
            "cost_usd_total": total,
            "cost_usd_per_completed_interview": total / completed if (total is not None and completed) else None,
            "input_tokens_reported": sum(tok_in),
            "output_tokens_reported": sum(tok_out),
            "events_with_unknown_tokens": len(events) - min(len(tok_in), len(tok_out)),
        },
        "raw": attempts,
    }


def gate(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    integrity = sum(s["integrity_errors"] for s in summaries)
    with_errors = sum(s["attempts_with_errors"] for s in summaries)
    return {"passed": with_errors == 0, "integrity_errors": integrity, "attempts_with_errors": with_errors,
            "note": "Gated on integrity and operational errors only; natural-language scores are non-gating."}


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def _f(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _counts(d: dict[str, int]) -> str:
    return ", ".join(f"`{k}` x{v}" for k, v in d.items()) or "none"


def render_markdown(meta: dict[str, Any], gate_info: dict[str, Any], summaries: list[dict[str, Any]]) -> str:
    L = ["# Mock interviewer benchmark", "",
         f"- Started (UTC): {meta['started_utc']}",
         f"- Base URL: {meta['base_url']}",
         f"- Models: {', '.join(meta['models'])}",
         f"- Repetitions per model: {meta['repetitions']}  |  Cases: {meta['cases']}  |  Fixture sha256: `{meta['fixtures_sha256'][:12]}`",
         "- Data: synthetic scripted candidates only.",
         f"- Gate: **{'PASS' if gate_info['passed'] else 'FAIL'}** (integrity errors: {gate_info['integrity_errors']}, "
         f"attempts with errors: {gate_info['attempts_with_errors']}). Natural-language scores are non-gating.", "",
         "## Comparison", "",
         "| Model | Overall | Accuracy | Quality | Context | Consistency | Report | Completed | Integrity errors "
         "| Attempts w/ errors | TTFT p50/p95 ms | Gen latency p50/p95 ms | Known cost USD | Cost per completed USD | Unpriced events |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        sc, lt, sp = s["scores"], s["latency"], s["spend"]
        L.append("| {m} | {o} | {a} | {q} | {c} | {k} | {r} | {done}/{n} | {ie} | {e}/{n} | {t50}/{t95} | {l50}/{l95} "
                 "| {cost} | {per} | {unp}/{ev} |".format(
                     m=s["model"], o=_f(s["overall"]), a=_f(sc["accuracy"]), q=_f(sc["quality"]), c=_f(sc["context"]),
                     k=_f(sc["consistency"]), r=_f(sc["report"]), done=s["completed_attempts"], n=s["attempts"],
                     ie=s["integrity_errors"], e=s["attempts_with_errors"],
                     t50=_f(lt["ttft_ms"]["p50"], 1), t95=_f(lt["ttft_ms"]["p95"], 1),
                     l50=_f(lt["generation_latency_ms"]["p50"], 1), l95=_f(lt["generation_latency_ms"]["p95"], 1),
                     cost=_f(sp["cost_usd_known_total"], 6), per=_f(sp["cost_usd_per_completed_interview"], 6),
                     unp=sp["events_with_unknown_cost"], ev=sp["events"]))
    for s in summaries:
        rr = s["report_repeatability"]
        L += ["", f"## {s['model']}", "", "### Served model and versions (as emitted by /usage)", "",
              f"- Served models: {_counts(s['served_models'])}; events not served by `{s['model']}`: {s['model_mismatch_events']}",
              f"- Model versions: {_counts(s['model_versions'])}",
              f"- Prompt versions: {_counts(s['prompt_versions'])}; drift: {'yes' if s['prompt_version_drift'] else 'no'}",
              "", "### Repeatability across repetitions", "",
              f"- Interviewer reply consistency (check agreement): {_f(s['scores']['consistency'])}; "
              f"exact reply text agreement: {_f(s['exact_reply_agreement'])}",
              f"- Report label agreement: {_f(rr['label_agreement'])}; rubric score agreement: {_f(rr['score_agreement'])}; "
              f"max overall-score spread: {_f(rr['max_overall_spread'])}",
              "", "### By category", "",
              "| Category | Accuracy | Quality | Context | Consistency |", "|---|---|---|---|---|"]
        for c, d in s["by_category"].items():
            L.append(f"| {c} | {_f(d['accuracy'])} | {_f(d['quality'])} | {_f(d['context'])} | {_f(d['consistency'])} |")
        L += ["", "### Errors", ""]
        L += [f"- {k}: {v}{' (integrity)' if k in INTEGRITY_ERRORS else ''}" for k, v in s["error_counts"].items()] or ["- none"]
        L += ["", "### Latency (ms)", "", "| Metric | n | p50 | p95 | max |", "|---|---|---|---|---|"]
        for k, d in s["latency"].items():
            L.append(f"| {k} | {d['n']} | {_f(d['p50'], 1)} | {_f(d['p95'], 1)} | {_f(d['max'], 1)} |")
        sp = s["spend"]
        L += ["", "### Spend (as reported by the API only)", "",
              f"- Known-only cost: {_f(sp['cost_usd_known_total'], 6)} USD over {sp['events_with_known_cost']} priced events",
              f"- Unknown-cost events: {sp['events_with_unknown_cost']} of {sp['events']}; attempts without usage data: "
              f"{sp['attempts_without_usage']} (never estimated)",
              f"- Total cost: {_f(sp['cost_usd_total'], 6)} USD (n/a if any cost is unknown)",
              f"- Cost per completed scripted interview: {_f(sp['cost_usd_per_completed_interview'], 6)} USD "
              f"(all spend, including failed calls, / {s['completed_attempts']} completed)",
              f"- Reported tokens in/out: {sp['input_tokens_reported']}/{sp['output_tokens_reported']} "
              f"({sp['events_with_unknown_tokens']} events without token counts)",
              "", "### Weakest cases (accuracy)", "",
              "| Case | Category | Completed | Accuracy | Quality | Context | Consistency | Labels |",
              "|---|---|---|---|---|---|---|---|"]
        worst = sorted(s["per_case"].items(), key=lambda kv: (kv[1]["accuracy"] is None, kv[1]["accuracy"] or 0))[:5]
        for cid, d in worst:
            L.append(f"| {cid} | {d['category']} | {d['completed']}/{d['attempts']} | {_f(d['accuracy'])} | "
                     f"{_f(d['quality'])} | {_f(d['context'])} | {_f(d['consistency'])} | {', '.join(d['labels'])} |")
        L += ["", "### Failing checks", ""]
        if s["failing_checks"]:
            L += ["| Case | Check | Failed/runs |", "|---|---|---|"]
            L += [f"| {d['case']} | {d['check']} | {d['failed']}/{d['runs']} |" for d in s["failing_checks"][:15]]
            if len(s["failing_checks"]) > 15:
                L.append(f"\n{len(s['failing_checks']) - 15} more in summary.json `failing_checks`.")
        else:
            L.append("- none")
    L += ["", "## Notes", "",
          "- Scores are automated, rule-based checks in [0,1]; see benchmark/README.md. Overall = weighted mean "
          "(accuracy .30, quality .25, context .20, consistency .15, report .10); latency and spend are reported separately.",
          "- Exit status is driven only by integrity/operational errors; natural-language scores are informational.",
          "- Latency is measured elapsed time of API calls on this machine, run sequentially. It says nothing about "
          "how long a real interview would take.",
          "- Cost is only what the API reported. Missing prices are counted as unknown, never estimated or extrapolated.",
          "- Consistency and repeatability compare repetitions of the same case; with one repetition they are n/a."]
    return "\n".join(L) + "\n"


def run_benchmark(base: str, models: list[str], reps: int, out: Path, fixtures: Path, timeout: float) -> int:
    cases = load_cases(fixtures)
    preflight(base, models, timeout)
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summaries = []
    for model in models:
        attempts = []
        for case in cases:
            for rep in range(1, reps + 1):
                attempts.append(run_attempt(base, model, case, rep, timeout))
        s = summarize_model(model, attempts)
        summaries.append(s)
        print(f"[{model}] done: {s['completed_attempts']}/{len(attempts)} completed, "
              f"{s['attempts_with_errors']} with errors, {s['integrity_errors']} integrity errors", file=sys.stderr)
    meta = {"started_utc": started, "base_url": base, "models": models, "repetitions": reps,
            "cases": len(cases), "fixtures_sha256": hashlib.sha256(Path(fixtures).read_bytes()).hexdigest(),
            "weights": WEIGHTS}
    g = gate(summaries)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"meta": meta, "gate": g, "models": summaries}, indent=2),
                                      encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(meta, g, summaries), encoding="utf-8")
    print(f"wrote {out / 'summary.json'} and {out / 'summary.md'}", file=sys.stderr)
    return 0 if g["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark the mock interviewer through its HTTP API.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--models", default="offline", help="comma-separated model IDs (default: offline)")
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output directory")
    ap.add_argument("--fixtures", default=str(DEFAULT_FIXTURES))
    ap.add_argument("--timeout", type=float, default=120.0, help="per-request seconds")
    args = ap.parse_args(argv)
    try:
        base = validate_base_url(args.base_url)
        models = parse_models(args.models)
        if not 1 <= args.repetitions <= MAX_REPS:
            raise ConfigError(f"--repetitions must be 1..{MAX_REPS}")
        if args.timeout <= 0:
            raise ConfigError("--timeout must be positive")
        return run_benchmark(base, models, args.repetitions, Path(args.out), Path(args.fixtures), args.timeout)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
