# Mock Interview Studio

Practice a text interview for an engineering, QA, AI engineering, program management or product management role. Choose a level, round and 30- or 60-minute target. Review the extracted resume, add an optional job description and begin. Alex handles technical roles. Jordan handles the management roles.

## Start on Windows

Use Python 3.12 or later, Node.js 22.12 or later and PowerShell 7 (`pwsh`). From this checkout, run the following commands.

```powershell
.\setup.ps1
.\start.ps1
```

Open [Mock Interview Studio](http://127.0.0.1:8000). Setup installs dependencies and builds the interface. Once installed, the default **Local simulation** runs entirely on this computer.

Submit an answer, note or code excerpt when ready. Each submission has its own turn ID. Refresh the page to resume. End the interview to see feedback linked to your answers, download a PDF or delete the session. Code submissions are stored as text. Scores use provisional practice heuristics, and unassessed competencies appear separately.

## Run the automated pilot

```powershell
.\.venv\Scripts\python.exe scripts/verify.py
```

This builds the UI, runs the Python tests, starts a temporary server with an isolated SQLite database, drives an interview in headless Chromium and replays the synthetic cases three times each. Windows can use installed Chrome. GitHub Actions runs the same offline checks on pushes and pull requests. Evaluation output goes to `artifacts/benchmark/summary.md` and `summary.json`. Browser screenshots go to `artifacts/browser-smoke/`.

The first offline pilot completed 84 of 84 scripted sessions. [Measured baseline](docs/offline-baseline.md)

## Compare hosted interviewers later

The server reads `OPENROUTER_API_KEY` and `INTERVIEW_MODELS` from its process environment. Set the latter to a comma-separated list of exact provider model IDs when ready. Starting the app with these values makes those models selectable. Selecting one sends the reviewed documents and submitted conversation to that provider. Keep credentials in your local environment. A hosted benchmark sends only the synthetic fixtures and incurs provider charges.

```powershell
.\.venv\Scripts\python.exe scripts/verify.py --models $env:INTERVIEW_MODELS --repetitions 3
```

Compare completion, evidence quality, consistency, latency and reported cost together. The offline run establishes the application baseline. Hosted performance and commercial pricing need their own measurements. [Benchmark methodology](benchmark/README.md) · [Pilot and launch milestones](docs/pilot.md)

## How it fits together

The React/TypeScript interface and FastAPI service share one origin. SQLite stores reviewed document text, submitted turns, private assessment state, usage events and final reports. Uploaded files are parsed in memory. The default database is `data/interview.db`. Set `INTERVIEW_DB` to change it. Keep the service on loopback and use one server worker for this pilot.

The interviewer uses either the offline adapter or an explicitly selected hosted model. Claude Code is a separate development tool. This checkout selects the `opus` alias for new Claude Code sessions.
