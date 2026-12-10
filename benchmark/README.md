# Benchmark

End-to-end benchmark of the mock interviewer. It drives the **real HTTP API**
(`/api/models`, `/api/sessions`, `/turns`, `/usage`, `/finish`, `/report`,
`/report.pdf`, `DELETE`) with scripted, **synthetic** candidates. No real
resumes, people or company data are used, and the default model is the
network-free `offline` fixture.

## Run

```bash
# start the app first (offline needs no keys), then:
python benchmark/run.py --base-url http://127.0.0.1:8000 --models offline \
    --repetitions 3 --out benchmark/results
```

| Flag | Default | Meaning |
|---|---|---|
| `--base-url` | `http://127.0.0.1:8000` | Server origin. No credentials/query allowed. |
| `--models` | `offline` | Comma-separated model IDs; each must appear in `GET /api/models`. |
| `--repetitions` | `3` | Runs per case per model (1-20). |
| `--out` | `benchmark/results` | Directory for `summary.json` and `summary.md`. |
| `--fixtures` | `benchmark/fixtures/cases.json` | Case file. |
| `--timeout` | `120` | Per-request seconds. |

## Exit codes and gating

| Code | Meaning |
|---|---|
| `0` | Clean: no integrity or operational errors. |
| `1` | Run finished, results written, but at least one attempt recorded an error. |
| `2` | Bad config; nothing is written. |

Only errors gate. **Natural-language scores (quality, context, scripted
behaviour terms, consistency) never change the exit code**; they are measured
and reported.

- **Integrity errors** (hard failures, counted in `integrity_errors`):
  `turn_not_recorded`, `turn_changed` (stored text/kind differs from what was
  sent, or an earlier turn changed), `turn_duplicate` (two candidate turns for
  one submission, a retry with the same `request_id` that alters the
  transcript, duplicate turn ids, non-increasing `seq`), `report_invalid`,
  `evidence_invalid`, `pdf_invalid`.
- **Operational errors**: `session_http`, `turn_http`, `retry_failed`,
  `no_reply`, `session_state`, `finish_state`, `usage_http`,
  `usage_total_mismatch`, `provider_event_error`, `model_mismatch`,
  `report_http`, `cleanup_failed`.

**Fails closed:** empty model entries, a model the server does not list, bad
URL, bad fixtures or an unreachable server abort before any session is created.
**Silent model mismatch:** a usage event whose `model` is not exactly the one
requested (for example a fallback, or a provider-resolved snapshot ID) is a
`model_mismatch` error.

## Environment (server side)

| Variable | Purpose |
|---|---|
| `INTERVIEW_DB` | SQLite path used by the backend. Point it at a throwaway file for benchmarks. |
| `OPENROUTER_API_KEY` | Enables remote models. Never logged or returned. |
| `INTERVIEW_MODELS` | Comma-separated allow-list of remote IDs (`vendor/model`). Only these are offered by `/api/models`, and only if the key is set. |
| `OPENROUTER_BASE_URL` | Default `https://openrouter.ai/api/v1`; must be https (http only for localhost). |
| `INTERVIEW_REMOTE_TIMEOUT` | Provider request timeout seconds (default 60). |
| `INTERVIEW_MAX_TOKENS` | Completion cap (default 400). |

Benchmarking a remote model sends the synthetic resume/JD/answers to that
provider and **spends real money**; only do so deliberately.

## Fixtures

`fixtures/cases.json` has **28 cases** across all five roles, three levels and
three round types. Every session uses `target_minutes` 30 (the default) or 60;
the backend accepts only these, and the loader rejects anything else.

Categories: `baseline`, `nerves` (explicit nervousness), `stuck`, `injection`
(in candidate text and in the resume), `concurrency` (collision talk), `retry`
(same `request_id` resent), `note` (no reply expected), and:

- `progression` (`eng-sysdesign-shortcode-race`): the Engineering
  system-design script. The candidate proposes "random six-character codes"
  (the interviewer should probe **collisions**), then says they will "check
  before insert" (the interviewer should raise the **concurrent-insert race**
  *and* an atomic guard such as a unique constraint), then answers with a
  unique index plus retry (the follow-up should build on that).
- `multi_turn` (`ai-mid-multiturn`, 60 minutes): four substantive answers
  across competencies, so the report can reach a real label instead of
  `Insufficient evidence`.

Each step may carry `expect`: `question`, `context_terms` (any must appear),
`any` (expected behaviour terms), `all` (list of term groups; each group must
match) and `none` (forbidden terms). Expectations describe what a good
interviewer should do; they are not tuned to make any model score 1.0.

The offline fixture (`backend/providers.py`) is deterministic. Its token counts
are synthetic word counts and its cost is `0.0` (nothing is billed).

## Scoring (all automated, in [0, 1], non-gating)

- **quality**: reply length bounds; no prompt/plan leakage (`system prompt:`,
  resume tags, `target competency:`, `difficulty:` ...); `honest_identity` (no
  false claim to be human); not a duplicate of an earlier reply; asks a
  question when expected. Truthful AI disclosure such as "I am an AI
  interviewer" is expected and never penalised.
- **context**: reply grounded in what the candidate said (`context_terms`, else
  word overlap/role vocabulary); per session, role- and level-appropriate
  vocabulary.
- **accuracy**: scripted behaviour (`any`/`all`/`none`), turn stored verbatim,
  idempotent retry, no reply to notes, opening discloses AI and asks a
  question, usage events recorded with the requested model and OK status.
- **consistency** (interviewer reply consistency): agreement of every check
  outcome across repetitions of a case. `exact_reply_agreement` is also
  reported; real models are expected to vary in wording.
- **report**: the integrity checks below, as a share.
- **overall** = accuracy .30 + quality .25 + context .20 + consistency .15 +
  report .10 (missing parts re-normalised). Latency and spend are **not**
  folded in.

A failed reply scores zero on all its checks. `failing_checks` lists every
check that failed with its case and fail rate, so weak cases are visible
rather than averaged away.

### Report integrity (gating)

- shape: label, summary, competencies with name, advice and an `evidence` list;
- `scores_in_bounds`: every score is `null` or a finite number in [0, 5];
- `scores_supported`: every non-null score cites evidence (an unassessed
  competency with `null` score is fine);
- `evidence_grounded`: each quote is a substring of the cited **candidate**
  turn (a trailing `…` truncation is allowed);
- `overall_consistent`: `overall` is `null` iff nothing is scored, otherwise the
  mean of the scores (±0.05);
- `label_supported`: a verdict other than "Insufficient evidence" needs at
  least two scored competencies and `answers_scored` ≥ 3;
- `pdf_valid` (`%PDF-` header, `startxref` pointing at `xref`, catalog and page
  objects, `%%EOF`) and `pdf_matches_report` (PDF contains the report label).

### Repeatability (separate from reply consistency)

`report_repeatability.label_agreement` and `score_agreement` are the modal
share of the report label and of each competency's score across repetitions;
`max_overall_spread` is the largest max-min spread of `overall` for a case.

## Latency and spend

- `client_turn_ms`: wall time of each `POST /turns`. `ttft_ms` and
  `generation_latency_ms` come from the server's `/usage` events with OK status.
  p50/p95 use nearest-rank. Runs are sequential on one machine.
- These are API-call timings only, not real interview duration.
- `cost_usd_known_total`: sum of reported `cost_usd` over all events, including
  failed calls and failed attempts. Unknown costs (`null`, e.g. error events or
  a model without reported cost) are counted in `events_with_unknown_cost` and
  never estimated.
- `cost_usd_total` and `cost_usd_per_completed_interview` (all spend divided by
  `completed_attempts`) are `null` if any event cost is unknown or any
  attempt's usage could not be read (`attempts_without_usage`).
- `served_models`, `model_versions`, `prompt_versions`: exact counts of the
  values `/usage` emitted (`unreported` when absent); `model_mismatch_events`
  and `prompt_version_drift` flag silent changes.

## Output fields

`summary.json` = `{meta, gate, models[]}`. `gate` = `{passed,
integrity_errors, attempts_with_errors, note}`. Each model has `attempts`,
`completed_attempts` (all steps accepted, session finished, report retrieved),
`attempts_with_errors`, `integrity_errors`, `error_counts`, `overall`, `scores`,
`exact_reply_agreement`, `report_repeatability`, `served_models`,
`model_versions`, `prompt_versions`, `prompt_version_drift`,
`model_mismatch_events`, `by_category`, `per_case`, `failing_checks`,
`latency`, `spend` and `raw` attempts. `summary.md` renders the same values
(comparison table, versions, repeatability, categories, errors, latency, spend,
weakest cases, top failing checks).

## Tests

`pytest tests/test_benchmark.py` runs offline: an end-to-end run against the
real backend app (served in-process by uvicorn, offline model, temp SQLite),
fault injection against a fake HTTP API (changed/duplicate turns, invalid
PDF/evidence/scores, model mismatch, unknown cost, garbage replies that must
not gate), aggregation on hand-computed data, and a local fake SSE server for
the OpenRouter adapter. No network access or keys are needed.
