import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, isTerminalError, newRequestId } from "./api";
import type { Report, Session } from "./api";

const ROLES = ["Engineering", "QA", "AI Engineering", "Program Management", "Product Management"];
const LEVELS = ["Junior", "Mid", "Senior"];
const ROUNDS = ["Technical", "Behavioral", "System design"];
const DURATIONS = [30, 60];
const LOCAL_MODEL = "offline";
const KEY = "mi.session";
const pendingKey = (id: string) => `mi.pending.${id}`;
const modelKey = (id: string) => `mi.model.${id}`;

type Pending = { request_id: string; kind: "chat" | "note" | "code"; text: string; hint?: boolean };
const HINT_TEXT = "May I have a hint?";

const isLocal = (m: string) => m === LOCAL_MODEL;
const modelLabel = (m: string) => (isLocal(m) ? "Local simulation (no AI model)" : m);

const ROUND_FOCUS: Record<string, string> = {
  Technical: "Hands-on problem solving, correctness, and how you reason about trade-offs.",
  Behavioral: "Specific past situations: your actions, decisions, and measurable results.",
  "System design": "Requirements, architecture, scaling, and failure modes.",
};
const LEVEL_BAR: Record<string, string> = {
  Junior: "Fundamentals and learning ability; guidance is acceptable.",
  Mid: "Independent delivery and sound judgment on well-scoped problems.",
  Senior: "Ownership of ambiguity, design decisions, and influence beyond your own tasks.",
};

function fmt(s: number) {
  const n = Math.max(0, Math.floor(s));
  return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, "0")}`;
}

export default function App() {
  const [session, setSession] = useState<Session | null>(null);
  const [booting, setBooting] = useState(true);
  const [bootErr, setBootErr] = useState("");
  const [report, setReport] = useState<Report | null>(null);

  const boot = useCallback(() => {
    const id = localStorage.getItem(KEY);
    if (!id) {
      setBooting(false);
      return;
    }
    setBooting(true);
    setBootErr("");
    api
      .get(id)
      .then(setSession)
      .catch((e) => {
        if (e instanceof ApiError && e.status === 404) {
          localStorage.removeItem(KEY);
          localStorage.removeItem(pendingKey(id));
          localStorage.removeItem(modelKey(id));
        } else {
          setBootErr(
            e instanceof ApiError && e.status === 0
              ? "Can't reach the server. Your session is kept and will resume when it's back."
              : `Couldn't load your session: ${(e as Error).message}`,
          );
        }
      })
      .finally(() => setBooting(false));
  }, []);
  useEffect(boot, [boot]);

  const leave = () => {
    if (session) {
      localStorage.removeItem(pendingKey(session.id));
      localStorage.removeItem(modelKey(session.id));
    }
    localStorage.removeItem(KEY);
    setSession(null);
    setReport(null);
    setBootErr("");
  };

  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="top">
        <h1>Mock Interview Studio</h1>
        {session && <span className="chip">{session.status === "active" ? "In progress" : "Completed"}</span>}
      </header>
      <main id="main" tabIndex={-1}>
        {booting ? (
          <p role="status">Loading…</p>
        ) : bootErr ? (
          <section className="card stack" role="alert">
            <h2>Session unavailable</h2>
            <p>{bootErr}</p>
            <div className="actions">
              <button className="primary" onClick={boot}>Try again</button>
              <button onClick={leave}>Start a new interview</button>
            </div>
          </section>
        ) : !session ? (
          <Setup
            onStart={(s, model) => {
              localStorage.setItem(KEY, s.id);
              localStorage.setItem(modelKey(s.id), model);
              setSession(s);
            }}
          />
        ) : session.status === "completed" ? (
          <ReportView session={session} report={report} setReport={setReport} onDone={leave} />
        ) : (
          <Interview session={session} setSession={setSession} onGone={leave} />
        )}
      </main>
    </>
  );
}

function Setup({ onStart }: { onStart: (s: Session, model: string) => void }) {
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState(LOCAL_MODEL);
  const [modelErr, setModelErr] = useState("");
  const [role, setRole] = useState(ROLES[0]);
  const [level, setLevel] = useState(LEVELS[1]);
  const [round, setRound] = useState(ROUNDS[0]);
  const [minutes, setMinutes] = useState(30);
  const [resume, setResume] = useState("");
  const [resumeReviewed, setResumeReviewed] = useState(true);
  const [uploadedResume, setUploadedResume] = useState(false);
  const [jd, setJd] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [upMsg, setUpMsg] = useState("");

  const loadModels = useCallback(() => {
    setModelErr("");
    api
      .models()
      .then((m) => {
        setModels(m.models);
        setModel((cur) => (m.models.includes(cur) ? cur : m.models.includes(LOCAL_MODEL) ? LOCAL_MODEL : m.models[0] ?? LOCAL_MODEL));
      })
      .catch(() => setModelErr("Couldn't load the model list, so only the local simulation is available."));
  }, []);
  useEffect(loadModels, [loadModels]);

  const upload = async (f: File | undefined, set: (t: string) => void, label: string, isResume: boolean) => {
    if (!f) return;
    setUpMsg(`Reading ${f.name}…`);
    try {
      const r = await api.preview(f);
      set(r.text);
      if (isResume) {
        setUploadedResume(true);
        setResumeReviewed(false);
      }
      setUpMsg(`${label} extracted from ${f.name}. Check it and fix any errors below.`);
    } catch (e) {
      setUpMsg(`Could not read ${f.name}: ${(e as Error).message}. You can paste the text instead.`);
    }
  };

  const hosted = !isLocal(model);
  const ready = resume.trim().length > 0 && resumeReviewed && !busy;
  const start = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ready) return;
    setBusy(true);
    setErr("");
    try {
      onStart(
        await api.create({
          role, level, round_type: round, target_minutes: minutes,
          resume: resume.trim(), jd, model,
        }),
        model,
      );
    } catch (x) {
      setErr(
        x instanceof ApiError && x.status === 0
          ? "Can't reach the server. Check your connection and try again."
          : (x as Error).message,
      );
      setBusy(false);
    }
  };

  return (
    <div className="setup">
      <form className="card stack" onSubmit={start} aria-labelledby="setup-h">
        <div>
          <h2 id="setup-h">Set up your interview</h2>
          <p className="hint">Choose the interview, then add the resume it should be based on.</p>
        </div>

        <fieldset>
          <legend>Interview</legend>
          <div className="row">
            <label>Role
              <select value={role} onChange={(e) => setRole(e.target.value)}>
                {ROLES.map((r) => <option key={r}>{r}</option>)}
              </select>
            </label>
            <label>Level
              <select value={level} onChange={(e) => setLevel(e.target.value)}>
                {LEVELS.map((r) => <option key={r}>{r}</option>)}
              </select>
            </label>
            <label>Round
              <select value={round} onChange={(e) => setRound(e.target.value)}>
                {ROUNDS.map((r) => <option key={r}>{r}</option>)}
              </select>
            </label>
            <label>Duration
              <select value={minutes} onChange={(e) => setMinutes(Number(e.target.value))}>
                {DURATIONS.map((d) => <option key={d} value={d}>{d} minutes</option>)}
              </select>
            </label>
          </div>
        </fieldset>

        <fieldset>
          <legend>Interviewer</legend>
          <label>Interviewer model
            <select value={model} onChange={(e) => setModel(e.target.value)}>
              {(models.length ? models : [LOCAL_MODEL]).map((m) => (
                <option key={m} value={m}>{isLocal(m) ? "Local simulation (no AI model)" : m}</option>
              ))}
            </select>
          </label>
          {hosted ? (
            <p className="notice" id="model-note">
              {model} receives your reviewed documents and the answers, notes and code you submit.
            </p>
          ) : (
            <p className="notice local" id="model-note">
              <strong>Simulated locally.</strong> Replies come from a built-in simulation, not an AI model.
              Nothing is sent to a hosted model.
            </p>
          )}
          {modelErr && (
            <p className="warn" role="status">
              {modelErr} <button type="button" onClick={loadModels}>Retry</button>
            </p>
          )}
        </fieldset>

        <fieldset>
          <legend>Resume (required)</legend>
          <label>Upload PDF, DOCX or TXT
            <input type="file" accept=".pdf,.docx,.txt"
              onChange={(e) => upload(e.target.files?.[0], setResume, "Resume", true)} />
          </label>
          <label>Resume text
            <textarea rows={8} value={resume} required aria-required="true"
              onChange={(e) => { setResume(e.target.value); setResumeReviewed(!uploadedResume); }} />
          </label>
          {uploadedResume && (
            <label className="check">
              <input type="checkbox" checked={resumeReviewed} onChange={(e) => setResumeReviewed(e.target.checked)} />
              I've reviewed the extracted resume text and it is correct.
            </label>
          )}
        </fieldset>

        <fieldset>
          <legend>Job description (optional)</legend>
          <label>Upload PDF, DOCX or TXT
            <input type="file" accept=".pdf,.docx,.txt"
              onChange={(e) => upload(e.target.files?.[0], setJd, "Job description", false)} />
          </label>
          <label>Job description text
            <textarea rows={5} value={jd} onChange={(e) => setJd(e.target.value)} />
          </label>
        </fieldset>
        <p role="status" className="hint">{upMsg}</p>

        {err && <p className="error" role="alert">{err}</p>}
        <div className="actions">
          <button className="primary" disabled={!ready} aria-describedby="start-help">
            {busy ? "Starting…" : "Start interview"}
          </button>
          <span className="hint" id="start-help">
            {!resume.trim() ? "Add your resume to continue." : !resumeReviewed ? "Confirm the resume text to continue." : "This is practice; the interviewer is not a real person."}
          </span>
        </div>
      </form>

      <aside className="card preview" aria-label="Interview preview">
        <h2>Your interview</h2>
        <p className="big-line">{level} {role}</p>
        <dl>
          <dt>Round</dt><dd>{round} · {minutes} minutes</dd>
          <dt>Focus</dt><dd>{ROUND_FOCUS[round]}</dd>
          <dt>Expected bar</dt><dd>{LEVEL_BAR[level]}</dd>
          <dt>Interviewer</dt><dd>{modelLabel(model)}</dd>
          <dt>Questions drawn from</dt>
          <dd>{resume.trim() ? (jd.trim() ? "Your resume and the job description" : "Your resume") : "Add a resume to personalize"}</dd>
        </dl>
      </aside>
    </div>
  );
}

function Interview({ session, setSession, onGone }: {
  session: Session; setSession: (s: Session) => void; onGone: () => void;
}) {
  const id = session.id;
  const [text, setText] = useState("");
  const [pending, setPending] = useState<Pending | null>(() => {
    try {
      return JSON.parse(localStorage.getItem(pendingKey(id)) || "null");
    } catch {
      return null;
    }
  });
  const [sending, setSending] = useState(false);
  const [err, setErr] = useState("");
  const [offline, setOffline] = useState(false);
  const [gone, setGone] = useState(false);
  const [left, setLeft] = useState(session.remaining_seconds);
  const [confirmEnd, setConfirmEnd] = useState(false);
  const [finishing, setFinishing] = useState(false);
  const [stream, setStream] = useState("");
  const [accepted, setAccepted] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);
  const sendingRef = useRef(false);
  const genRef = useRef(0);
  const skipDeltas = useRef(false);
  const abortRef = useRef<AbortController | null>(null);
  const model = session.model ?? localStorage.getItem(modelKey(id));

  useEffect(() => () => abortRef.current?.abort(), []);
  useEffect(() => setLeft(session.remaining_seconds), [session.remaining_seconds]);
  useEffect(() => {
    const t = setInterval(() => setLeft((x) => Math.max(0, x - 1)), 1000);
    return () => clearInterval(t);
  }, []);
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "nearest" });
  }, [session.turns.length]);

  // reconnect: poll and recover. A poll that started before, or overlaps, a send/finish is stale
  // and must not overwrite the streamed state.
  const refresh = useCallback(async () => {
    if (sendingRef.current) return;
    const gen = genRef.current;
    try {
      const s = await api.get(id);
      if (sendingRef.current || genRef.current !== gen) return;
      setSession(s);
      setOffline(false);
    } catch (e) {
      if (sendingRef.current || genRef.current !== gen) return;
      if (e instanceof ApiError && e.status === 404) setGone(true);
      else setOffline(true);
    }
  }, [id, setSession]);
  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 5000);
    const on = () => refresh();
    window.addEventListener("online", on);
    window.addEventListener("focus", on);
    return () => {
      clearInterval(t);
      window.removeEventListener("online", on);
      window.removeEventListener("focus", on);
    };
  }, [refresh]);

  const clearPending = (p: Pending) => {
    localStorage.removeItem(pendingKey(id));
    setPending(null);
    if (!p.hint) setText((cur) => cur || p.text); // keep the unsent draft, exactly as typed
  };

  const submit = async (p: Pending) => {
    const ac = new AbortController();
    abortRef.current = ac;
    sendingRef.current = true;
    genRef.current++;
    skipDeltas.current = false;
    setSending(true);
    setErr("");
    setStream("");
    setAccepted(false);
    localStorage.setItem(pendingKey(id), JSON.stringify(p));
    setPending(p);
    try {
      const s = await api.turnStream(
        id,
        { request_id: p.request_id, kind: p.kind, text: p.text, ...(p.hint ? { hint: true } : {}) },
        {
          onSession: (x) => {
            setSession(x);
            setAccepted(true);
            // Replay of an already-answered request: the reply is in the session, don't re-show deltas.
            skipDeltas.current = x.turns[x.turns.length - 1]?.speaker === "interviewer";
          },
          onDelta: (t) => {
            if (!skipDeltas.current) setStream((c) => c + t);
          },
        },
        ac.signal,
      );
      if (ac.signal.aborted) return;
      localStorage.removeItem(pendingKey(id));
      setPending(null);
      setStream("");
      setSession(s);
      if (!p.hint) setText("");
      setOffline(false);
    } catch (e) {
      if (ac.signal.aborted) return;
      setStream("");
      const m = (e as Error).message;
      if (isTerminalError(e)) {
        // Retrying can never succeed: clear pending (new request_id next time) and keep the draft.
        clearPending(p);
        setErr(`${m}. This message wasn't accepted${p.hint ? "." : "; your draft is kept below so you can edit it."}`);
      } else {
        // keep pending with same request_id so retry is idempotent
        setErr(`${m}. Your message is saved — retry when ready.`);
        if (e instanceof ApiError && e.status === 0) setOffline(true);
      }
    } finally {
      if (!ac.signal.aborted) {
        sendingRef.current = false;
        genRef.current++;
        setSending(false);
      }
    }
  };

  const send = (kind: Pending["kind"]) => {
    // Trim only chat/notes; code keeps its exact whitespace.
    if (!text.trim() || pending || sending) return;
    submit({ request_id: newRequestId(), kind, text: kind === "code" ? text : text.trim() });
  };

  const askHint = () => {
    if (pending || sending) return;
    submit({ request_id: newRequestId(), kind: "chat", text: HINT_TEXT, hint: true });
  };

  const finish = async () => {
    if (sendingRef.current) return;
    setFinishing(true);
    setErr("");
    genRef.current++;
    try {
      if (pending) {
        try {
          const s = await api.turn(id, {
            request_id: pending.request_id, kind: pending.kind, text: pending.text,
            ...(pending.hint ? { hint: true } : {}),
          });
          localStorage.removeItem(pendingKey(id));
          setPending(null);
          setSession(s);
        } catch (e) {
          const m = (e as Error).message;
          if (isTerminalError(e)) {
            clearPending(pending);
            setErr(`Your last message couldn't be delivered: ${m}. It's back in the response box. End the interview again to finish without it.`);
          } else {
            setErr(`${m}. Your last message is saved and the interview wasn't ended — retry when ready.`);
            if (e instanceof ApiError && e.status === 0) setOffline(true);
          }
          setFinishing(false);
          setConfirmEnd(false);
          return;
        }
      }
      setSession(await api.finish(id));
    } catch (e) {
      setErr(
        e instanceof ApiError && e.status === 0
          ? "Can't reach the server, so the interview wasn't ended. Try again once you're back online."
          : (e as Error).message,
      );
      setFinishing(false);
      setConfirmEnd(false);
    }
  };

  if (gone) {
    return (
      <section className="card stack" role="alert">
        <h2>This session no longer exists</h2>
        <p>It was deleted or expired on the server.</p>
        <div className="actions"><button className="primary" onClick={onGone}>Start a new interview</button></div>
      </section>
    );
  }

  const label: Record<string, string> = { chat: "Answer", note: "Note", code: "Code" };
  return (
    <div className="studio">
      <section className="card" aria-label="Interview status">
        <div className="meta">
          <span><strong>{session.role}</strong>{session.level ? ` · ${session.level}` : ""}{session.round_type ? ` · ${session.round_type}` : ""}</span>
          {session.persona && <span>Interviewer: {session.persona}</span>}
          {model && <span>Model: {modelLabel(model)}</span>}
          <span className="timer"><span className="sr">Time remaining </span>{fmt(left)}</span>
        </div>
        {left === 0 && <p className="hint">Time is up. End the interview to get your report.</p>}
        {offline && (
          <p className="warn" role="alert">
            Connection lost — retrying automatically. Anything you've sent is saved.{" "}
            <button onClick={refresh}>Retry now</button>
          </p>
        )}
      </section>

      <section className="card transcript" aria-label="Transcript">
        <h2>Transcript</h2>
        <ol className="log" aria-live="polite">
          {session.turns.map((t) => (
            <li key={String(t.id)} className={`turn ${t.speaker}`}>
              <div className="who">
                {t.speaker === "interviewer" ? "Interviewer" : "You"}
                {t.kind !== "chat" && <span className="chip">{t.kind}</span>}
                <small> #{t.seq}</small>
              </div>
              {t.kind === "code" ? <pre>{t.text}</pre> : <p>{t.text}</p>}
            </li>
          ))}
          {pending && !accepted && (
            <li className="turn candidate pending">
              <div className="who">You <span className="chip">{sending ? "sending…" : "not delivered"}</span></div>
              {pending.kind === "code" ? <pre>{pending.text}</pre> : <p>{pending.text}</p>}
            </li>
          )}
          {sending && (
            <li className="turn interviewer streaming" aria-busy="true">
              <div className="who">Interviewer</div>
              <p>{stream || "Interviewer is replying…"}</p>
            </li>
          )}
        </ol>
        <div ref={endRef} />
      </section>

      <section className="card" aria-label="Your response">
        {pending && !sending && (
          <div className="warn" role="alert">
            <p>Your {pending.hint ? "hint request" : label[pending.kind].toLowerCase()} hasn't been delivered yet.</p>
            <div className="actions">
              <button onClick={() => submit(pending)}>Retry sending</button>
              <button
                onClick={() => {
                  clearPending(pending);
                  setErr("");
                }}
              >Discard and edit</button>
            </div>
          </div>
        )}
        {err && <p className="error" role="alert">{err}</p>}
        <label>Your response
          <textarea rows={7} value={text} onChange={(e) => setText(e.target.value)} disabled={!!pending}
            placeholder="Type an answer, write a note, or paste code…" />
        </label>
        <div className="actions">
          <button className="primary" onClick={() => send("chat")} disabled={!text.trim() || !!pending}>Send answer</button>
          <button onClick={() => send("note")} disabled={!text.trim() || !!pending}>Save as note</button>
          <button onClick={() => send("code")} disabled={!text.trim() || !!pending}>Submit as code</button>
          <button onClick={askHint}
            disabled={!!pending || sending || finishing || session.hints_remaining === 0}>
            Ask for hint{session.hints_remaining !== undefined ? ` (${session.hints_remaining} left)` : ""}
          </button>
          <span className="spacer" />
          {confirmEnd ? (
            <>
              <button className="danger" onClick={finish} disabled={finishing || sending}>{finishing ? "Finishing…" : "Confirm end"}</button>
              <button onClick={() => setConfirmEnd(false)}>Keep going</button>
            </>
          ) : (
            <button onClick={() => setConfirmEnd(true)}>End interview</button>
          )}
        </div>
      </section>
    </div>
  );
}

function ReportView({ session, report, setReport, onDone }: {
  session: Session; report: Report | null; setReport: (r: Report) => void; onDone: () => void;
}) {
  const [err, setErr] = useState("");
  const [confirmDel, setConfirmDel] = useState(false);
  const load = useCallback(() => {
    setErr("");
    api.report(session.id).then(setReport).catch((e) =>
      setErr(e instanceof ApiError && e.status === 0 ? "Can't reach the server" : (e as Error).message),
    );
  }, [session.id, setReport]);
  useEffect(() => { if (!report) load(); }, [report, load]);

  const del = async () => {
    try {
      await api.remove(session.id);
      onDone();
    } catch (e) {
      setErr((e as Error).message);
      setConfirmDel(false);
    }
  };
  const turnMap = new Map(session.turns.map((t) => [String(t.id), t]));
  const where = (turnId: string | number) => {
    const t = turnMap.get(String(turnId));
    if (!t) return "Transcript excerpt";
    return `${t.speaker === "candidate" ? "Your" : "Interviewer's"} ${t.kind === "chat" ? "message" : t.kind} · turn ${t.seq}`;
  };
  const model = session.model ?? localStorage.getItem(modelKey(session.id));
  const hintsUsed = report?.hints_used ?? session.hints_used;

  return (
    <div className="studio">
      <section className="card">
        <h2>Interview report</h2>
        {model && <p className="hint">Interviewer: {modelLabel(model)}</p>}
        {err && (
          <p className="error" role="alert">
            {err} <button onClick={load}>Retry</button>
          </p>
        )}
        {!report && !err && <p role="status">Generating report…</p>}
        {report && (
          <>
            {report.label && <p><span className="chip big">{report.label}</span></p>}
            {report.summary && <p>{report.summary}</p>}
            {hintsUsed !== undefined && <p className="hint">Hints used: {hintsUsed}</p>}
          </>
        )}
        <div className="actions">
          <a className="btn" href={api.pdfUrl(session.id)} download>Download PDF</a>
          <button onClick={onDone}>New interview</button>
          <span className="spacer" />
          {confirmDel ? (
            <>
              <button className="danger" onClick={del}>Confirm delete</button>
              <button onClick={() => setConfirmDel(false)}>Cancel</button>
            </>
          ) : (
            <button onClick={() => setConfirmDel(true)}>Delete session data</button>
          )}
        </div>
      </section>
      {report?.competencies.map((c) => (
        <section className="card" key={c.name} aria-label={c.name}>
          <h3>{c.name} <span className="chip">{c.score === null ? "Not assessed" : `${c.score}/5`}</span></h3>
          {c.score === null && <p className="hint">Not enough evidence in the transcript to score this.</p>}
          {c.score !== null && c.uncertainty && (
            <p className="hint">
              Uncertainty: {c.uncertainty}
              {c.answers !== undefined ? ` (based on ${c.answers} answer${c.answers === 1 ? "" : "s"})` : ""}
            </p>
          )}
          {c.evidence.length > 0 && (
            <ul className="evidence">
              {c.evidence.map((e, i) => (
                <li key={i}>
                  <blockquote>“{e.quote}”</blockquote>
                  <small>{where(e.turn_id)}</small>
                </li>
              ))}
            </ul>
          )}
          {c.advice && <p><strong>Advice:</strong> {c.advice}</p>}
        </section>
      ))}
    </div>
  );
}
