"""Browser smoke test of the candidate journey (offline model, synthetic data).

Usage:
    python scripts/browser_smoke.py --base-url http://127.0.0.1:8000 [--channel chrome] [--no-screenshots]

Journey: setup -> answer -> note -> code -> reload -> end early -> report + PDF -> delete.
Every action waits on the real API response it triggers. Screenshots go to artifacts/.
"""
import argparse
import io
import re
import sys
import uuid
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_MS = 20_000
M = uuid.uuid4().hex[:8]
RESUME = "Synthetic Candidate\nBackend Engineer, Example Corp 2020-2024\n- Cut p95 latency 800ms to 250ms with a cache.\nSkills: Python, SQL"
JD = "Backend Engineer: design and operate Python APIs, improve reliability and latency."
ANSWER = f"[{M}] I cut p95 latency from 800ms to 250ms by profiling and adding a cache."
NOTE = f"[{M}-note] Measure first, cache second."
CODE = f"# {M}-code\ndef get(store, key, load):\n    return store.setdefault(key, load(key))"


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def is_call(method, suffix):
    return lambda r: r.request.method == method and r.url.split("?")[0].endswith(suffix) and "/api/" in r.url


def run(page, base, shot):
    problems = []
    interrupted_request = []
    page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
    # 404s (favicon, post-deletion lookups) are expected; only 5xx and real console errors count.
    page.on("response", lambda r: r.status >= 500 and problems.append(f"{r.status} {r.request.method} {r.url}"))
    def console(message):
        if message.type != "error" or "404" in message.text:
            return
        if interrupted_request and "ERR_FAILED" in message.text and message.location.get("url", "").endswith("/turns"):
            return
        problems.append(f"console: {message.text}")
    page.on("console", console)

    print("[smoke] setup", flush=True)
    with page.expect_response(is_call("GET", "/api/models")) as models:
        page.goto(base + "/")
    check(models.value.ok and "offline" in models.value.json()["models"], "offline model not advertised")
    page.get_by_role("heading", name="Set up your interview").wait_for()

    page.get_by_label("Interviewer model").select_option("offline")
    page.get_by_label("Duration").select_option("30")
    upload = page.get_by_role("group", name="Resume (required)").locator("input[type=file]")
    with page.expect_response(is_call("POST", "/api/preview")) as preview:
        upload.set_input_files({"name": "synthetic.txt", "mimeType": "text/plain", "buffer": RESUME.encode()})
    check(preview.value.ok, "resume preview failed")
    resume = page.get_by_role("textbox", name="Resume text")
    check(resume.input_value() == RESUME, "resume preview changed the input")
    resume.fill(RESUME + "\nFocus: reliability.")
    page.get_by_role("checkbox", name=re.compile("reviewed")).check()
    page.get_by_label(re.compile("Job description text")).fill(JD)
    shot("01-setup")
    with page.expect_response(is_call("POST", "/api/sessions")) as created:
        page.get_by_role("button", name=re.compile("start", re.I)).click()
    check(created.value.ok, f"create session failed: {created.value.status}")
    sid = created.value.json()["id"]
    base_api = f"{base}/api/sessions/{sid}"

    response = page.get_by_role("textbox", name="Your response")
    response.wait_for()

    def send(button, text, kind):
        response.fill(text)
        with page.expect_response(is_call("POST", "/turns")) as r:
            page.get_by_role("button", name=button).click()
        check(r.value.ok, f"{kind} turn failed: {r.value.status}")
        check("text/event-stream" in r.value.headers.get("content-type", ""), "turn did not use streaming")
        expect(response).to_have_value("")
        expect(response).to_be_enabled()
        turns = page.request.get(base_api).json()["turns"]
        check(any(t["kind"] == kind and M in t["text"] and t["speaker"] == "candidate" for t in turns),
              f"{kind} turn not stored")
        return turns

    print("[smoke] answer, note, code", flush=True)
    turns = send("Send answer", ANSWER, "chat")
    check(turns[-1]["speaker"] == "interviewer", "no interviewer follow-up after answer")
    page.get_by_label("Transcript").get_by_text(ANSWER).wait_for()
    send("Save as note", NOTE, "note")
    send("Submit as code", CODE, "code")
    page.get_by_label("Transcript").locator("pre").filter(has_text=f"{M}-code").wait_for()
    print("[smoke] interrupt delivery, reload and replay", flush=True)
    recovery_text = f"[{M}-recovery] I would verify the rollback with a sample of 100 requests."
    def lose_reply(route):
        interrupted_request.append(route.request.post_data_json["request_id"])
        result = route.fetch()
        check(result.ok and "event: done" in result.text(), "server did not commit before disconnect")
        route.abort("failed")
    page.route("**/turns", lose_reply, times=1)
    response.fill(recovery_text)
    page.get_by_role("button", name="Send answer").click()
    retry = page.get_by_role("button", name="Retry sending")
    retry.wait_for()
    page.reload()
    with page.expect_response(is_call("POST", "/turns")) as replay:
        retry.click()
    check(replay.value.request.post_data_json["request_id"] == interrupted_request[0], "retry ID changed")
    expect(response).to_be_enabled()
    stored = page.request.get(base_api).json()
    check(sum(t["text"] == recovery_text for t in stored["turns"]) == 1, "answer duplicated or lost")
    events = page.request.get(base_api + "/usage").json()["events"]
    check(sum(e["request_id"] == interrupted_request[0] for e in events) == 1, "retry generated another reply")
    interrupted_request.clear()
    with page.expect_response(is_call("POST", "/turns")):
        page.get_by_role("button", name=re.compile("Ask for hint")).click()
    expect(page.get_by_role("button", name="Ask for hint (2 left)")).to_be_enabled()
    shot("02-transcript")

    print("[smoke] reload", flush=True)
    with page.expect_response(is_call("GET", f"/api/sessions/{sid}")):
        page.reload()
    page.get_by_label("Transcript").get_by_text(ANSWER).wait_for()
    page.get_by_label("Transcript").get_by_text(NOTE).wait_for()

    print("[smoke] end early", flush=True)
    page.get_by_role("button", name="End interview").click()
    with page.expect_response(is_call("POST", "/finish")) as fin:
        page.get_by_role("button", name="Confirm end").click()
    check(fin.value.ok and fin.value.json()["status"] == "completed", "finish did not complete the session")

    print("[smoke] report and PDF", flush=True)
    page.get_by_role("heading", name="Interview report").wait_for()
    page.get_by_role("link", name="Download PDF").wait_for()
    report = page.request.get(base_api + "/report")
    check(report.ok, f"report returned {report.status}")
    comps = report.json()["competencies"]
    ids = {str(t["id"]) for t in page.request.get(base_api).json()["turns"]}
    check(comps and any(c["evidence"] for c in comps), "report has no evidence")
    check(all(str(e["turn_id"]) in ids for c in comps for e in c["evidence"]), "evidence cites unknown turn")
    shot("03-report")
    with page.expect_download() as dl:
        page.get_by_role("link", name="Download PDF").click()
    pdf = PdfReader(io.BytesIO(Path(dl.value.path()).read_bytes()))
    pdf_text = " ".join(p.extract_text() for p in pdf.pages)
    check(report.json()["label"] in pdf_text and M in pdf_text, "PDF omitted practice result or candidate evidence")

    print("[smoke] delete", flush=True)
    page.get_by_role("button", name="Delete session data").click()
    with page.expect_response(is_call("DELETE", f"/api/sessions/{sid}")) as d:
        page.get_by_role("button", name="Confirm delete").click()
    check(d.value.ok, f"delete failed: {d.value.status}")
    page.get_by_role("heading", name="Set up your interview").wait_for()
    check(page.request.get(base_api).status == 404, "session still retrievable after delete")
    check(page.request.get(base_api + "/report").status == 404, "report still available after delete")
    check(page.evaluate("localStorage.getItem('mi.session')") is None, "session id left in localStorage")
    check(not problems, "browser problems:\n  " + "\n  ".join(problems))
    return sid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--channel", default=None, help="browser channel, e.g. chrome; default: Playwright Chromium")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--no-screenshots", action="store_true")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    out = None if args.no_screenshots else ROOT / "artifacts" / "browser-smoke"
    if out:
        out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=not args.headed)
        context = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
        context.set_default_timeout(TIMEOUT_MS)
        page = context.new_page()
        shot = (lambda n: page.screenshot(path=str(out / f"{n}.png"), full_page=True)) if out else (lambda n: None)
        try:
            run(page, base, shot)
        except Exception as exc:  # noqa: BLE001 - report any failure, exit nonzero
            if out:
                page.screenshot(path=str(out / "failure.png"), full_page=True)
            print(f"[smoke] FAILED\n{type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        finally:
            context.close()
            browser.close()
    print("[smoke] PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
