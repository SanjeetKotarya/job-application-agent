# Update Log

### 2026-12-25

- Created the Google ADK-based `job_application_agent`.
- Configured Gemini model and agent instructions.
- Added the job description analysis tool.
- Added detection for predefined technical skills.
- Added experience requirement extraction and word counting.
- Added PDF resume text extraction using `pypdf`.
- Added resume folder and PDF path validation.
- Added user guidance to avoid invented resume or qualification details.
- Added a local `resumes/` folder for the PDF extraction tool. Personal resume
  files in this folder should remain local and must not be committed.
- Added `.gitignore` rules for the virtual environment, environment files and
  Python cache files.
- Created this README to document project progress and future updates.
- Added a local FastAPI web server and browser-based chat interface.
- Connected browser chat sessions to the existing Google ADK agent.
- Added PDF resume upload from any browser-accessible location, with in-memory
  text extraction and a 10 MB size limit.
- Moved the conversation scrollbar to the viewport edge and added safe
  formatting for common Markdown in agent replies.
- Added local SQLite-backed semantic response caching with Sentence
  Transformers embeddings, FAISS indexing, cache eligibility and safety
  checks, expiry, and fail-open behavior.
- Added loopback-restricted cache management APIs and an integrated dashboard
  for metrics, charts, entries, configuration, maintenance, and health.
- Added focused cache and chat/API tests plus a reproducible local
  microbenchmark that does not make Gemini requests.
- Added local SQLite-backed conversation history, transcript restoration after
  app restarts, saved-chat deletion, and resume-text exclusion from persisted
  user messages.
- Added asynchronous Gemini judge evaluation, weighted scores, local job and
  result persistence, retries, synthetic datasets, batch runs, and position,
  verbosity, model-family, and consistency experiments.
- Added an integrated AI Evaluation dashboard and local-only APIs, with
  explicit consent for manual/custom evaluation content and resume context
  excluded from automatic judging by default.
- Added mocked evaluator, persistence, API, cache-hit, resume-privacy, and
  dataset-run tests, plus an opt-in synthetic judge benchmark harness. No live
  judge benchmark or bias result is claimed.
- Added page-aware resume-to-job matching with local semantic retrieval,
  explicit Gemini consent, validated evidence citations, an advisory weighted
  coverage summary, and a dedicated browser dashboard. Match inputs/results
  are not persisted.

### 2026-12-26

- Excluded local PDFs under `resumes/` from future Git adds and added a folder
  placeholder. Git history could not be audited in the current workspace.
- Added 60 hand-authored synthetic resume/requirement cases, an offline
  retrieval benchmark, and focused benchmark tests. The initial local run
  retrieved 48/50 annotated passages at rank 1 and 50/50 within rank 2; no
  Gemini or judge requests were made.
- Added an opt-in end-to-end Gemini resume-matching benchmark with explicit
  provider-call confirmation, per-case checkpoints/resume, classification and
  citation metrics, and focused tests. The resumed run completed all 60 cases:
  status accuracy was 51/60 (85%), with six false positives concentrated in
  limited/negative and near-miss evidence. No human-adjudicated benchmark is
  claimed.
- Defined specialist responsibilities, target typed input/output contracts,
  tool boundaries, and privacy-preserving handoff rules.
- Implemented the bounded Google ADK coordinator with Resume and Job Matching
  specialists, consent-gated request-scoped resume tools, and focused tests
  for agent topology, injected tool context, privacy boundaries, limits, and
  explicit matcher failures/timeouts. Real Gemini routing has not been
  integration tested.

### 2026-12-27

- Added deterministic ADK Runner handoff tests for both Resume and Job
  Matching using scripted models. No Gemini/provider calls were made for these
  tests.
- Ran a provider-backed routing smoke test with synthetic resume and job
  description text. Gemini handed each request to the expected specialist;
  no personal resume content was used.
- Removed the project-folder resume-reading tool and its consent disclosure.
  Chat now uses only PDFs explicitly attached by the user; the legacy
  `.gitignore` protection remains for local files.
- Added a standalone MCP server for local job-description analysis and
  consent-gated resume matching over stdio, with focused protocol and privacy
  tests. No Gemini request was made by the tests.
- Added a Docker Compose local run with CPU-only PyTorch, persistent local-data
  and model-cache volumes, non-root/read-only runtime settings, a loopback-only
  port, and a health endpoint. Built the runtime and test images, ran all 70
  tests in the test image, verified health and database persistence across
  restart, and confirmed CPU embedding-model download and offline reload. No
  Gemini request was made. Compose used port 18000 because port 8000 was already
  occupied.

### 2026-12-28

- Added one retry for Resume Match responses that fail schema validation,
  explicit failure after a second invalid response, and mocked tests for both
  recovery and repeated failure.
- Added strict benchmark accuracy fields that count failed assessments as
  incorrect, then reran both approved synthetic sets with the current prompt.
  The original set scored 56/60 (93.3%), including one provider 503 counted
  incorrect; the separate 12-case set scored 11/12 (91.7%). No final response
  failed schema validation. The reports are retained in ignored `.cache/`.
- Updated the README and benchmark reference with category results, mismatches,
  provider failure, and the limitation that prompt development reused these
  synthetic cases; no prompt changes were made after the run.
- Ran the full local test suite after the retry and reporting changes:
  101 passed. The suite uses fake or mocked provider clients and made no Gemini
  requests.
- Clarified that the public repository is for independent local installations,
  added clone/setup guidance, and added the MIT license selected by the owner.
- Added a GitHub Actions workflow to run the local test suite on pushes and
  pull requests without provider credentials.
