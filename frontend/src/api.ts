export type Turn = {
  id: string | number;
  seq: number;
  speaker: "candidate" | "interviewer";
  kind: string;
  text: string;
};
export type Session = {
  id: string;
  status: "active" | "completed";
  persona?: string;
  role: string;
  level?: string;
  round_type?: string;
  model?: string;
  remaining_seconds: number;
  hints_used?: number;
  hints_remaining?: number;
  turns: Turn[];
};
export type Evidence = { turn_id: string | number; quote: string };
export type Competency = {
  name: string;
  score: number | null;
  uncertainty?: string;
  answers?: number;
  evidence: Evidence[];
  advice?: string;
};
export type Report = {
  label?: string;
  summary?: string;
  hints_used?: number;
  answers_scored?: number;
  competencies: Competency[];
};
export type NewSession = {
  role: string;
  level: string;
  round_type: string;
  target_minutes: number;
  resume: string;
  jd: string;
  model: string;
};
export type TurnBody = { request_id: string; kind: string; text: string; hint?: boolean };
export type StreamHandlers = {
  onSession?: (s: Session) => void;
  onDelta?: (text: string) => void;
};

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public code?: string,
    public validation: string[] = [],
  ) {
    super(message);
  }
}

// Codes the server uses when the request itself can never succeed as sent.
const TERMINAL_CODES = new Set([
  "empty_text", "idempotency_conflict", "session_completed", "time_expired",
  "hint_limit", "not_found", "validation_error", "bad_host", "bad_origin",
]);
// Codes where resending the same request_id is safe and may succeed.
const RETRYABLE_CODES = new Set([
  "provider_error", "internal", "network", "stream_incomplete", "bad_frame", "bad_response", "rate_limited",
]);

/** True when retrying the identical request cannot succeed, so a pending request may be cleared. */
export function isTerminalError(e: unknown): boolean {
  if (!(e instanceof ApiError)) return false;
  if (e.code && TERMINAL_CODES.has(e.code)) return true;
  if (e.code && RETRYABLE_CODES.has(e.code)) return false;
  return e.status >= 400 && e.status < 500 && e.status !== 408 && e.status !== 429;
}

function describe(d: unknown): string {
  if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map(describe).filter(Boolean).join("; ");
  if (d && typeof d === "object") {
    const o = d as Record<string, unknown>;
    if (typeof o.msg === "string") {
      const loc = Array.isArray(o.loc) ? o.loc.filter((x) => x !== "body").join(".") : "";
      return loc ? `${loc}: ${o.msg}` : o.msg;
    }
    if (o.message !== undefined) return describe(o.message);
    if (o.detail !== undefined) return describe(o.detail);
    try {
      return JSON.stringify(d);
    } catch {
      return "";
    }
  }
  return d == null ? "" : String(d);
}

function errorFrom(status: number, body: unknown): ApiError {
  const b = (body && typeof body === "object" ? body : {}) as Record<string, unknown>;
  const d = b.detail ?? b.error ?? b.message ?? body;
  const validation = Array.isArray(d) ? d.map(describe).filter(Boolean) : [];
  let code: string | undefined;
  if (d && typeof d === "object" && !Array.isArray(d) && typeof (d as { code?: unknown }).code === "string") {
    code = (d as { code: string }).code;
  } else if (typeof b.code === "string") code = b.code;
  else if (validation.length) code = "validation_error";
  const msg = describe(d) || `Request failed (${status})`;
  return new ApiError(msg, status, code, validation);
}

async function failure(res: Response): Promise<ApiError> {
  let body: unknown;
  try {
    body = await res.json();
  } catch {
    /* non-JSON error body */
  }
  return errorFrom(res.status, body);
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    throw new ApiError("Network unavailable", 0, "network");
  }
  if (!res.ok) throw await failure(res);
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

// ---- SSE consumption -------------------------------------------------------

type Frame = { event: string; data: string };

function parseFrame(raw: string): Frame | null {
  let event = "message";
  const data: string[] = [];
  for (const line of raw.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    const i = line.indexOf(":");
    const field = i < 0 ? line : line.slice(0, i);
    let value = i < 0 ? "" : line.slice(i + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  return data.length || event !== "message" ? { event, data: data.join("\n") } : null;
}

/** Yields complete SSE frames; a trailing frame without a blank-line terminator is discarded. */
async function* frames(reader: ReadableStreamDefaultReader<Uint8Array>): AsyncGenerator<Frame> {
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buf += dec.decode(value, { stream: true });
    // A lone trailing CR may be half of a CRLF split across chunks; hold it back.
    const held = buf.endsWith("\r") ? "\r" : "";
    const parts = (held ? buf.slice(0, -1) : buf).replace(/\r\n?/g, "\n").split("\n\n");
    buf = (parts.pop() ?? "") + held;
    for (const p of parts) {
      const f = parseFrame(p);
      if (f) yield f;
    }
  }
}

const isSession = (x: unknown): x is Session =>
  !!x && typeof x === "object" && Array.isArray((x as Session).turns) && typeof (x as Session).id === "string";

async function turnStream(
  id: string, b: TurnBody, h: StreamHandlers = {}, signal?: AbortSignal,
): Promise<Session> {
  let res: Response;
  try {
    res = await fetch(`/api/sessions/${encodeURIComponent(id)}/turns`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(b),
      signal,
    });
  } catch {
    throw signal?.aborted
      ? new ApiError("Cancelled", 0, "aborted")
      : new ApiError("Network unavailable", 0, "network");
  }
  if (!res.ok) throw await failure(res);
  const ct = res.headers.get("content-type") ?? "";
  if (!ct.includes("text/event-stream") || !res.body) {
    try {
      const s = await res.json();
      if (isSession(s)) return s;
    } catch {
      /* fall through */
    }
    throw new ApiError("Unexpected response from the server", res.status, "bad_response");
  }
  const reader = res.body.getReader();
  let completed: Session | undefined;
  try {
    for await (const f of frames(reader)) {
      let data: unknown;
      try {
        data = f.data ? JSON.parse(f.data) : undefined;
      } catch {
        throw new ApiError("Received a malformed reply from the server", res.status, "bad_frame");
      }
      if (f.event === "session") {
        if (isSession(data)) h.onSession?.(data);
      } else if (f.event === "delta") {
        const t = (data as { text?: unknown } | undefined)?.text;
        if (typeof t === "string") h.onDelta?.(t);
      } else if (f.event === "done") {
        if (!isSession(data)) throw new ApiError("Received a malformed reply from the server", res.status, "bad_frame");
        completed = data;
      } else if (f.event === "error") {
        const e = errorFrom(res.status, { detail: data });
        throw new ApiError(e.message || "The interviewer couldn't reply", res.status, e.code ?? "internal", e.validation);
      }
    }
  } catch (e) {
    if (e instanceof ApiError) throw e;
    throw signal?.aborted
      ? new ApiError("Cancelled", 0, "aborted")
      : new ApiError("The connection was interrupted", 0, "network");
  } finally {
    if (!completed) reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
  if (completed) return completed;
  throw new ApiError("The connection closed before the reply finished", 0, "stream_incomplete");
}

export const api = {
  models: () => req<{ models: string[] }>("/api/models"),
  create: (b: NewSession) => req<Session>("/api/sessions", json("POST", b)),
  get: (id: string) => req<Session>(`/api/sessions/${encodeURIComponent(id)}`),
  turn: (id: string, b: TurnBody) =>
    req<Session>(`/api/sessions/${encodeURIComponent(id)}/turns`, json("POST", b)),
  turnStream,
  finish: (id: string) =>
    req<Session>(`/api/sessions/${encodeURIComponent(id)}/finish`, json("POST")),
  report: (id: string) => req<Report>(`/api/sessions/${encodeURIComponent(id)}/report`),
  pdfUrl: (id: string) => `/api/sessions/${encodeURIComponent(id)}/report.pdf`,
  remove: (id: string) =>
    req<unknown>(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }),
  preview: (file: File) =>
    req<{ text: string }>(
      `/api/preview?filename=${encodeURIComponent(file.name)}`,
      { method: "POST", body: file, headers: { "Content-Type": "application/octet-stream" } },
    ),
};

export const newRequestId = () =>
  typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
