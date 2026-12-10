# Mock Interviewer pilot

Individual job seekers practice a specific role and round with a disclosed AI interviewer. A successful session ends with evidence the candidate can revisit and a concrete next practice exercise. The six Workbench initiatives track foundation, intake, interview, submissions, feedback, and model evaluation.

## Scope of the offline pilot

The interviewer uses a deterministic local simulation until a provider is configured. Final feedback uses simple text and code signals. A score describes the submitted evidence under that prototype rubric. The readiness labels are practice-oriented and require calibration with independently graded examples. Keep customer decisions, hiring predictions and pricing decisions outside these scores. The browser and benchmark runs exercise the product with synthetic documents.

## Pilot decisions

Use Alex for technical roles and Jordan for program and product management. Product management ownership is provisional. Use text submissions for chat, notes and code. Treat code as candidate evidence. Keep the pilot on loopback and use synthetic resumes in unattended runs. Participants review the extracted resume and job description before selecting a hosted model. Use session deletion after a pilot unless the participant chooses to retain it locally. Keep private transcripts and API keys out of benchmark reports and Git.

## Choosing the first hosted model

Replay the same cases and repetitions on an identified model version. Inspect completion and errors first, then evidence fidelity, follow-up quality, consistency, p50 and p95 first-token and total latency, and per-completed-session cost. Record missing prices as unknown. Include failed-call spend when available. Treat the rule-based offline adapter as a regression fixture. Only nominate a paid model after measuring acceptable quality on held-out cases and session cost with the actual provider. Scripted sessions estimate inference cost per scripted workload. A timed human pilot must establish how that workload represents a 30- or 60-minute interview.

## Revenue validation

Start with a single engineering interview round. Invite a small group of job seekers who have an upcoming interview, measure completion and whether the report helped them change an answer, then ask whether they would pay for another session. Record a conversion only when a purchase occurs. Calculate contribution per paid session as price collected less payment fees, inference and variable hosting costs. Repeat with another round once the first shows repeat demand. Public access, billing, operational deletion, authentication, backups and a hosting decision are launch milestones. Practice labels require human calibration before making predictive claims.
