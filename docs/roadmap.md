# Roadmap and Handoff

This section records the agreed next steps and proposed future direction so
work can continue in a later session. Items below are planned, not implemented,
unless they are already listed under [Key Features](../README.md#key-features).
Keep this roadmap updated as work is completed or priorities change.

### Current project position

- The project already has a Google ADK/Gemini chat agent, browser app,
  PDF-resume analysis, a local semantic cache, a local LLM-as-a-Judge
  evaluation framework, a separate resume-to-job matching page, an approved
  local job tracker, a standalone stdio MCP server, and a Docker Compose setup
  for local use.
- Resume matching currently uses local vector retrieval over page-level resume
  excerpts, then sends selected evidence and job-description excerpts to Gemini
  only after explicit consent. It validates citation IDs and does not persist
  match inputs or results.
- The evaluation framework, cache, and chat history are local features. The
  README documents the offline resume-retrieval baseline and end-to-end Gemini
  evaluations on the original 60-case set and the separate 12-case
  experience-level set. The latest strict scores were 56/60 and 11/12; these
  synthetic cases also informed prompt development, so they are not held-out
  estimates. The LLM judge has not been validated against human scores for
  resume matching.
- The source repository is public under MIT for independent local use. Each
  app instance remains single-user and bound to loopback, not a shared public
  service. Chat, tracker, cache, and evaluation databases contain plaintext
  data. The Docker configuration also binds only to loopback; containerization
  does not make the app safe for public exposure in its current configuration.
- A GitHub Actions workflow runs the test suite on pushes and pull requests;
  it does not require provider credentials or make Gemini calls.

### Proposed future architecture

The proposed architecture is based on the project diagram discussed during
planning. It is a target, not a description of the current implementation:

- **Browser application:** chat, resume upload, and eventually job tracking.
- **AI orchestrator:** Google ADK routes requests to specialist agents.
- **Specialist agents:** Resume Agent, Job Matching Agent, Interview Agent,
  and Career Agent.
- **Shared AI engineering infrastructure:** the existing semantic cache and
  LLM evaluator, improved retrieval/RAG where benchmarks justify it, and
  observability for tracing requests and agent/tool execution.
- **MCP:** a possible standard interface for exposing stable project
  capabilities to external agents; it is separate from the ADK orchestrator.

#### Specialist contracts and current implementation

The following typed request/result contracts are a target for specialist
workflows. The current ADK agents use natural-language handoffs and structured
tool results; they do not yet enforce a typed specialist request/response
envelope. A future envelope should include an explicit `workflow`, the user's
task, optional job-description excerpts, optional page-numbered resume text,
and per-request provider consent. Pass raw resume text only to the specialist
that needs it and only when consent permits the external call. Keep all resume
content and evidence in memory; do not put it in logs or persistent agent
state.

Resume evidence references use `{id, page, quote}`; job-description references
use `{source_id, text}`. The target contract expects each specialist to return
a validated result with `status` (`complete`, `needs_input`, or `failed`), a
concise summary, and a typed payload. `needs_input` identifies the missing
fields; `failed` includes a stable error code and a user-safe message.

| Agent | Input | Typed result payload | Tools and limits |
|---|---|---|---|
| Coordinator | User task, workflow intent, and availability/consent metadata | Selected specialist, required inputs, and one typed task payload | Routes only; no direct persistence or external actions |
| Resume Agent | User's resume question and page-numbered text from an attached PDF | `claims[{claim, evidence_id}]`, `suggestions[{change, evidence_ids}]`, `questions_for_user[]` | Use only the current upload's extracted text; ground each claim and suggestion in cited text; never invent qualifications |
| Job Matching Agent | Job-description text, resume pages, and explicit resume-content consent | Existing match shape: `summary`, `requirements[{source_id, is_requirement, priority, status, evidence_ids, rationale}]`, and cited `evidence[]` | Reuse `ResumeMatcher`; send only retrieved excerpts to Gemini; validate all IDs against retrieved evidence |
| Interview Agent | Job description; optional current-request resume evidence with consent | `questions[{question, job_source_ids, resume_evidence_ids, practice_focus}]` | Require job context; without resume evidence, generate role-based questions only; do not invent candidate examples |
| Career Agent | User goal and target role or job description; optional current-request resume evidence with consent | `gaps[{topic, status, job_source_ids, resume_evidence_ids, next_step}]`, `actions[]` | Without resume evidence, describe requirements to assess rather than candidate-specific gaps; treat absent resume evidence as “not documented” |

Handoffs are intent-driven: the coordinator invokes only the requested
specialist and chains specialists only when the user asks for a workflow that
requires it. Consent is checked for each request and is not inherited across
turns or specialist calls. Preserve source IDs through every handoff; reject
unknown citations and surface failures rather than silently falling back.
Consequential or external actions always require user confirmation. The
existing `analyse_job_description` tool and `ResumeMatcher` remain the initial
capabilities to reuse, not duplicate. PDF extraction happens only after a user
attaches a file through the browser.

The implemented coordinator routes to the Resume, Job Matching, Interview,
and Career Agents, reuses the existing matcher, and applies per-request
consent and execution bounds. The approved local job tracker and a separate
stdio MCP server are implemented. Production tracing and public deployment
remain out of scope.

#### Job tracking design (approved; implemented)

- One record represents one job opportunity/application. Company and role
  title are required; location, source URL, job description, and notes are
  optional.
- The current status is one of Saved, Preparing, Applied, Interviewing, Offer,
  Rejected, or Withdrawn. Archiving is a separate reversible flag and does not
  replace the outcome status.
- Notes are one editable field per record. The initial version has no
  timestamped activity log, status history, or reminders.
- Store records in a separate local SQLite database under `.cache/`. A full
  job description is saved only when the user includes it in a record. The
  database is local plaintext, like the app's other local data.
- The tracker does not store resumes or chat context, call an AI provider,
  or add job data to the semantic cache. Any future use of a saved job in chat
  must be an explicit user action.
- There is no automatic expiry. Users can permanently delete one record or
  clear all records with confirmation. No account or multi-user support is
  included.

### Prioritized work

#### 0. Protect personal data before sharing the repository

- [x] Owner confirmed the project was never pushed to any repository. This
  workspace has no Git metadata, so the confirmation could not be independently
  verified against Git history or remotes.
- [x] Existing resume-matching tests and benchmarks use synthetic data; use
  synthetic resumes for any future demos.
- [x] Exclude PDFs directly inside `resumes/` from future Git adds while
  the legacy ignore rule is in place. The application no longer relies on or
  scaffolds a project-local resume folder. This does not untrack a file that
  was already committed.
- [x] No history removal is currently applicable, based on the owner's
  confirmation that the project was never pushed. Revisit this if that
  information changes.
- [x] Remove the personal resume's filename and project-local resume folder
  from the README project tree.

The owner confirmed the project was never pushed, but the absence of Git
metadata means this cannot be independently checked from this workspace.

#### 1. Establish a resume-matching evaluation baseline

- [x] Create 50–60 permission-safe, synthetic resume/requirement cases with
  exact skills, semantic aliases, limited or negative evidence, near-miss
  technologies, missing evidence, and context/page-position examples.
- [x] Label the expected assessment status and relevant resume page/passages.
- [x] Run the production vector retrieval offline and measure passage recall
  at ranks 1–3 before changing the retrieval implementation.
- [x] Manually inspect representative retrievals in each category, including
  rank-1 misses and candidates returned for no-evidence cases.
- [x] Publish the dataset scope, method, measured retrieval results, and
  limitations in this README.
- [x] Run the end-to-end Gemini assessment for all 60 cases against the
  included hand-authored labels and publish classification and citation
  metrics. This was one model run; results are not real-world estimates.
- [x] The project owner reviewed the expected labels and all nine status
  disagreements and confirmed the existing labels. No labels were changed.
  This single review is not independent adjudication, and the LLM judge has
  not been validated against human scores for this matching task.

The existing evaluation framework and opt-in Gemini benchmark are useful
infrastructure, but a generic synthetic judge dataset is not a substitute for
a labeled resume-matching retrieval benchmark. Use synthetic or explicitly
consented content; do not send a personal resume to an evaluator by default.

#### 2. Improve retrieval only if the baseline shows a need

The initial synthetic baseline retrieved all 50 annotated passages within the
top 2 and had no top-3 misses. The end-to-end assessment's status errors
concentrated in limited/negative evidence, while all no-evidence cases were
classified correctly. This pointed to evidence interpretation rather than a
measured retrieval failure. The first experience-level prompt iteration
improved limited/negative accuracy from 4/10 to 9/10 but regressed exact-skill
and semantic-alias accuracy. A later correction recovered the four previously
regressed cases. After adding a one-time schema-validation retry, the current
prompt scored 56/60 on the original set and 11/12 on the owner-approved
experience-level set, with failed assessments counted incorrect. One original
case, `LIMIT-08`, ended with a provider 503; no final assessment failed schema
validation. Valid mismatches remained in `EXACT-06`, `ALIAS-05`, `LIMIT-09`,
and `BOUNDARY-08`. The synthetic cases have informed prompt changes and are
not held out, so the results may be optimistic. No prompt changes were made
after this run. These single-run results do not justify retrieval changes or
establish general accuracy.

- [x] Decide whether retrieval changes are currently justified: no. The
  production vector path retrieved every annotated passage within the top 2;
  the model's false positives cited retrieved passages labeled as limiting or
  non-supporting, so BM25 would not address the observed classification error.
- [ ] Revisit hybrid lexical (BM25) plus vector comparison only if expanded,
  human-reviewed cases show retrieval-specific misses, especially for exact
  skills, abbreviations, or phrases.
- [ ] Add a reranker only if it produces a measurable improvement worth its
  added latency and complexity.
- [x] Preserve evidence citations, explicit provider consent, and the current
  non-persistence behavior; no retrieval implementation was changed.
- [x] Add general prompt guidance to compare the requested experience level
  with evidence context; familiarity may be supported by relevant learning
  evidence, while training alone does not establish production or advanced
  experience.
- [x] Create a separate 12-case experience-level set and have the project owner
  review its expected labels before evaluation.
- [x] Run the original and new synthetic sets after the prompt change, preserve
  the earlier report files, and document improvements and regressions in the
  README and technical reference. The Gemini calls used synthetic text after
  explicit owner approval; reports remain in ignored `.cache/`.
- [x] Run both datasets again after the subsequent prompt correction and retain
  the reports separately. A one-time schema-validation retry was added and
  tested before the run. The latest strict scores were 56/60 and 11/12;
  `LIMIT-08` ended with a provider 503 and counted incorrect. No prompt changes
  were made afterward.
- [x] Report the baseline, post-guidance metrics, and observed regressions in
  the README and technical reference.

Do not add PostgreSQL/pgvector just to match a technology checklist. The
current local SQLite/FAISS approach is appropriate to the single-user local
scope unless measured needs or a multi-user deployment justify changing it.

#### 3. Build the multi-agent experience incrementally

- [x] Define agent responsibilities, typed input/output shapes, tool
  boundaries, and handoff/privacy rules before adding orchestration. The
  contracts are documented above.
- [x] Use Google ADK for the initial orchestrator, reusing the existing
  analysis and matching capabilities instead of duplicating their logic.
- [x] Start with Resume and Job Matching workflows.
- [x] Review the Interview and Career Agent boundaries and chat UX, then add
  both specialists. Interview prep requires a job description; Career
  guidance requires a goal and target role or job description. Resume use is
  optional and consent-gated for both.
- [x] Bound model calls, retries, and execution time; surface matcher failures
  explicitly; and require user consent before sending resume content to a
  provider.
- [x] Add focused tests for specialist topology, injected tool context,
  failure/timeout results, call limits, and privacy boundaries. Deterministic
  ADK Runner tests verify handoffs to both specialists without provider calls.
- [x] Run a provider-backed Gemini routing smoke test using only synthetic task
  text; the Resume and Job Matching routes reached their expected agents. No
  personal resume content was used. The new Interview and Career routes are
  covered by deterministic Runner tests without provider calls.
- [x] Design job tracking separately from the agent workflows. The project
  owner approved the fields, status list, notes model, and manual
  deletion/retention policy documented above.
- [x] Implement the approved local tracker with record CRUD, status updates,
  archive/unarchive, and explicit delete-one/clear-all actions.

Do not introduce LangGraph, PydanticAI, or another agent framework unless a
specific requirement demonstrates a benefit over the existing ADK setup.

#### 4. Add MCP as an interoperability feature

- [x] Once the underlying tools have stable interfaces, build a small MCP
  server exposing selected job-analysis and resume-matching capabilities.
- [x] Document and test its transport, input validation, errors, and
  consent/privacy behavior. Keep it separate from ADK orchestration; MCP is
  an integration protocol, not a replacement for the app's agent design.

#### 5. Containerize and prepare a safe demo deployment

- [x] Add a Docker-based local run, CPU/model dependency checks, persistent
  volumes, a health endpoint, a runtime/test image split, and setup docs.
- [x] Build both Docker targets and run the test suite inside the test image.
  Verify Compose health, tracker data across container restart, non-root and
  read-only runtime settings, CPU-only PyTorch, and embedding-model download
  and reuse from the model volume.
- [x] Confirm the current single-user, local-only scope and choose manual
  deletion for user-managed records; document stored data and the retention
  policy above.
- [x] Add individual and bulk deletion controls for queued/finished evaluation
  jobs, linked records, and experiment output; protect running jobs from
  deletion.
- [x] Bound uploaded PDF size, page count, and extracted text; reject encrypted
  files and avoid exposing parser exception details.
- [x] Cap complete chat and resume-match multipart requests at 12 MiB; move PDF
  parsing to a 15-second worker with POSIX CPU/address-space limits; sanitize
  application exception logs and disable Uvicorn access logging.
- [x] Add in-process sliding-window limits of 10 provider-triggering HTTP
  requests per client IP per minute and 10 MCP matching calls per server
  process; return HTTP 429 or an MCP retry result when limited.
- [ ] Before public deployment, add trusted ingress/per-user limits and
  provider-cost budgets that account for batch sizes, bias repeats, and retries.
- [ ] Before public deployment, configure a trusted ingress request-size limit,
  enforce a hard parser-worker memory cap on the deployment host, and audit
  third-party logs; the in-app body cap and POSIX worker limits are defense in
  depth only.
- [ ] If a multi-user public deployment is approved, implement authentication
  and per-user data isolation before exposing user data.
- [ ] Restrict or disable cache/evaluation administration endpoints and pages
  in a public deployment. Do not expose the current loopback development
  server or plaintext local databases.
- [ ] Use synthetic demo resumes and job descriptions. Publish a live link
  only after the security and privacy requirements for that deployment are
  met.
- [ ] Revisit PostgreSQL/pgvector only if the deployment's concurrency,
  durability, or retrieval needs warrant it.

#### 6. Add production observability and reliability as needed

- [ ] Add request/agent/tool tracing that records useful timing and failure
  information without logging resume text, secrets, or unnecessary personal
  data.
- [ ] Measure quality, latency, and cost alongside errors. Add model fallback
  behavior only with explicit, tested criteria and clear failure reporting.

### Suggested next session

Priority 0 is owner-confirmed as local-only, though this workspace cannot
independently verify Git history. Priority 1 now has a full 60-case Gemini
assessment; the project owner reviewed the hand-authored labels and all nine
status disagreements and confirmed the existing labels. The retrieval
baseline does not justify BM25 or reranking yet. The latest completed prompt
run scored 56/60 on the original set and 11/12 on the new set, counting failed
assessments incorrect. The original run had one provider 503; no final
assessment failed schema validation after the retry was added. The evaluation
cases are not held out from prompt development, and no prompt changes were
made after this run. Priority 3 has a bounded ADK coordinator with Resume,
Job Matching, Interview, and Career specialists.
Deterministic Runner tests verify each route; the earlier provider-backed
smoke test covered Resume and Job Matching only. The local job tracker, stdio
MCP server, and Docker setup are implemented and locally verified. Public
deployment remains deferred until its privacy and security prerequisites are
met.

### Lower-priority ideas

- Keep this as the flagship project rather than starting several shallow,
  unrelated demos. Use the work above to demonstrate production Python,
  APIs, SQL, testing, and Docker/Linux practices as they become relevant.
- Generate tailored resume suggestions and cover letters, grounded in the
  user's actual experience.
- Support more resume formats and OCR for scanned PDFs, with clear privacy
  and upload limits.
- Learn LoRA/fine-tuning, deep model-training mathematics, and additional
  agent frameworks only when a concrete project requirement calls for them;
  they are not prerequisites for the next steps above.
