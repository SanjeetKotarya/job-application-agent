# Technical and API Reference

## Current Features

- **Job description analysis**
  - Detects a predefined list of technical skills.
  - Extracts experience requirements written with years or yrs.
  - Reports the total word count of the job description.
- **Resume analysis**
  - Users attach a PDF from their computer through the browser interface.
  - Extracts text from every PDF page in memory and passes it to the agent
    only for the current request after explicit consent.
  - Does not search for or load files from a project resume folder.
- **AI guidance**
  - Provides structured, honest and practical job application advice.
  - Explains technical and non-technical requirements.
  - Supports resume improvement, interview practice, and career planning.
  - Avoids inventing qualifications or experience that are not present.
- **Bounded agent coordination**
  - A Google ADK coordinator routes resume-review requests to the Resume Agent
    and job-description or matching requests to the Job Matching Agent.
  - Interview prep uses a job description and optionally consented resume
    evidence; Career guidance uses the user's goal and target role, with
    resume-based gap analysis optional.
  - Limits each run to four model calls, uses one model attempt, and applies
    per-agent and matching-tool timeouts. Resume Match retries transient Gemini
    HTTP failures at most twice after the original request.
- **PDF upload handling**
  - Accepts unencrypted PDFs up to 10 MB, 60 pages, and 120,000 extracted
    characters.
  - Caps complete chat and resume-match multipart requests at 12 MiB and parses
    PDFs in a timed worker process; POSIX workers also have CPU and address-space
    limits.
  - Scanned or unreadable PDFs receive an explicit error response without
    exposing parser exception details.
- **Browser chat interface**
  - Provides browser-based chat, resume attachment, persistent conversation
    history, and light/dark themes.
  - Saves visible user and assistant messages to a local SQLite database and
    restores chat transcripts after browser or server restarts.
  - Rebuilds agent context from saved visible messages after each response;
    request-specific resume text and tool context are discarded. Reattach a
    resume and consent again for resume-specific follow-ups.
  - Lets users delete saved conversations from the sidebar.
  - Keeps the conversation scrollbar at the right edge while centering messages.
  - Formats common Markdown in agent replies, including headings, emphasis,
    lists, code, and horizontal rules.
  - Builds reply markup with safe text nodes rather than inserting raw HTML.
- **Persistent semantic response cache**
  - Stores eligible responses, vectors, settings, and metrics in local SQLite;
    uses a FAISS cosine-similarity index that can be rebuilt from SQLite.
  - Uses the local `all-MiniLM-L6-v2` embedding model; model weights are loaded
    on demand and may be downloaded the first time caching is used.
  - Conservatively bypasses resume uploads, personal or contextual requests,
    follow-up turns, tool executions, and requests that fail safety checks.
  - Preserves chat continuity by saving cache-hit turns to visible history and
    rebuilding the next ADK context from that transcript.
- **Cache monitoring dashboard**
  - Shows hit/miss and bypass metrics, response latency, estimated token/cost
    savings, cache entries, request logs, and storage/index health.
  - Supports cache configuration, entry search/sorting/pagination, deletion,
    clearing expired/all entries, and vector-index rebuilds.
  - Restricts cache administration endpoints to same-origin loopback requests.
- **LLM-as-a-Judge quality evaluation**
  - Uses a separate configurable Gemini judge call with schema-validated
    accuracy, relevance, completeness, groundedness, clarity, and
    instruction-following scores.
  - Queues automatic evaluations outside the chat response path; cache hits
    are not evaluated again. Jobs, retries, results, datasets, and experiment
    records persist in local SQLite.
  - Includes a synthetic test dataset, batch evaluation, manual evaluation,
    analytics, score explorer, and repeatability/bias experiments.
  - Keeps automatic evaluation and resume-context sharing disabled by default;
    manual, custom-dataset, and bias submissions require explicit confirmation.
- **Grounded resume-to-job matching**
  - Adds a dedicated Resume Match page for a PDF selected from any
    browser-accessible location and a pasted job description.
  - Extracts page-level resume excerpts and retrieves the most relevant
    passages locally with the existing Sentence Transformers embedding model.
  - Sends only the selected evidence excerpts and job-description excerpts to
    Gemini after explicit consent; validates that every citation refers to
    evidence retrieved for that requirement.
  - Shows page citations, supported/partial/missing requirements, and an
    advisory weighted coverage percentage. This is not a hiring score or proof
    that a candidate lacks a qualification.
  - Does not save the uploaded PDF, extracted resume text, matching request, or
    result to chat history or a match database.
- **Local job tracker**
  - Tracks company, role, optional job details and notes, and application status
    in a local plaintext SQLite database.
  - Supports status filtering, reversible archive/unarchive, record editing,
    and confirmed permanent deletion of one or all records.
  - Tracker records stay separate from chat, resume matching, and provider
    requests; there is no automatic expiration.
- **Local MCP server**
  - Exposes job-description analysis and optional resume-to-job matching as
    MCP tools over stdio, separate from ADK orchestration and without a
    network listener.
  - Job-description analysis is local. Resume matching requires a mandatory
    consent argument before selected resume evidence and job text can be sent
    to Gemini; inputs and results are not persisted by the MCP server.

## Project Structure

```text
AI Job Application Agent/
|-- job_agent/
|   |-- agent.py       # Google ADK agent configuration and instructions
|   |-- chat_history.py # Local SQLite chat transcript persistence
|   |-- job_tracking.py # Local SQLite job application tracker
|   |-- mcp_server.py  # Separate stdio MCP server
|   |-- pdf_parser.py  # Isolated PDF parsing with time and POSIX resource limits
|   |-- request_limits.py # Process-local sliding-window provider request limit
|   |-- request_body_limits.py # Whole multipart request size enforcement
|   |-- safe_logging.py # Sanitized application exception logging
|   |-- tools.py       # Job-description analysis and matching tools
|   |-- resume_matching.py # Local evidence retrieval and grounded match assessment
|   |-- cache/         # SQLite, FAISS, embeddings, eligibility, and metrics
|   |-- evaluation/    # Judge schemas, scoring, queue, datasets, and bias tests
|   |-- __init__.py    # Exposes the agent package
|   |-- .env.example   # Safe template for local Google AI configuration
|   `-- .env           # Local Google AI environment configuration (ignored)
|-- web.py             # Local FastAPI server and ADK chat integration
|-- web/
|   `-- index.html     # Browser-based chat interface
|-- Dockerfile
|-- compose.yaml
|-- .dockerignore
|-- benchmarks/
|   |-- benchmark_cache.py # Reproducible local cache microbenchmark
|   |-- benchmark_evaluation.py # Explicit Gemini judge benchmark on test data
|   |-- benchmark_resume_matching.py # Offline retrieval and opt-in Gemini match evaluation
|   `-- data/
|       |-- resume_matching_cases.json # Hand-authored synthetic benchmark cases
|       `-- resume_matching_evidence_level_cases.json # Separate experience-level cases
|-- tests/             # Focused cache, evaluation, matching, tracker, and API tests
|-- requirements.txt
|-- requirements-dev.txt
|-- .cache/             # Local chat, tracker, cache, evaluation data, and vector index
|-- .gitignore
`-- README.md
```

## Agent Configuration

The root coordinator is named `job_application_agent` and uses the
`gemini-3.5-flash-lite` model. It delegates to four specialists:

- `resume_agent` handles resume review and improvement using extracted text
  supplied in the current request. It has no resume-reading or filesystem tool.
- `job_matching_agent` handles job-description analysis and resume matching;
  it can call `analyse_job_description(job_description)` and
  `match_resume_to_job(job_description)`.
- `interview_agent` requires a job description and creates practice questions.
  A current-request resume is optional; when supplied with consent, it can use
  cited evidence for candidate-specific practice. It does not invent answers
  or personal examples.
- `career_agent` requires a stated goal and target role or job description. A
  current-request resume is optional for evidence-based gap guidance. Without
  resume evidence, it frames role requirements as areas to assess, not as
  skills the user lacks.

The agents reuse the existing analysis and matching implementations. Resume
tools require explicit per-request consent before processing resume content;
matching also requires an uploaded resume and job description. The ADK session
is discarded after each response and rebuilt from visible chat history, so
uploaded resume text and tool results are not carried into the next request.
Each agent has a timeout and one model attempt, and each run is capped at four
model calls. The dedicated Resume Match page retries transient provider HTTP
errors (408 and 5xx) up to two times, with short bounded backoff; a persistent
provider failure returns a temporary-unavailability message. The specialist
topology and tool boundaries have focused tests.

## Requirements

Runtime dependencies are listed in `requirements.txt`; test dependencies are
listed in `requirements-dev.txt`. Use Python 3.10 or newer. The first run of
the semantic cache may download the `all-MiniLM-L6-v2` model files from the
model host. Chat generation requires a Google API key.

## Setup

Create the virtual environment if needed, then activate it:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
```

Configure the Google AI credentials in `job_agent\.env`:

```text
GOOGLE_API_KEY=your_api_key_here
GOOGLE_GENAI_USE_VERTEXAI=FALSE
```

For a starter file, copy `job_agent\.env.example` to `job_agent\.env` and add
your own key.

Do not commit API keys or other secrets. The `.env` file is included in
`.gitignore`.

Install dependencies into the project's virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Run the Browser Chat

Start the app from the project root:

```powershell
.\.venv\Scripts\python.exe web.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. The chat
supports follow-up questions, suggested prompts, and saved conversations that
remain available after browser or server restarts. The sidebar stays fixed
while its conversation list and the chat area scroll independently. Delete a
saved chat with the × control beside it. Use the top-right control to switch
between light and dark themes; your theme choice is remembered by the browser.

To run without the included virtual environment, install the runtime
dependencies with `python -m pip install -r requirements.txt`, then run
`python web.py`.

## Run with Docker Compose

Install Docker Desktop (or Docker Engine with the Compose plugin), then from
the project root run (Compose v2.24 or newer is required for the optional
environment-file setting):

```powershell
if (-not (Test-Path job_agent\.env)) {
    Copy-Item job_agent\.env.example job_agent\.env
}
# Add your Google API key to job_agent\.env before using Gemini features.
docker compose up --build
```

The app is published only on `127.0.0.1:8000` by default. If that port is in
use, set a different `HOST_PORT` in the shell before running Compose; for
example, `$env:HOST_PORT = "18000"` publishes it on `127.0.0.1:18000`.
Compose passes values from `job_agent\.env` to the running container; the
environment file is excluded from the image. Persistent named volumes keep
local SQLite data and downloaded embedding-model files across container
rebuilds. The app runs as a non-root user with a read-only container filesystem;
only the data/model volumes and temporary filesystem are writable.
Compose enables a narrow Docker gateway exception for the existing local-admin
API guard: requests are accepted from the container's detected default-route
gateway only when the request Host is loopback, and any supplied Origin must
match it. Keep the published port loopback-only; do not set this option when
exposing the app to a network or running it outside this Compose setup.

The image installs CPU-only PyTorch and uses the existing CPU embedding path.
The first request that needs embeddings may download `all-MiniLM-L6-v2` into
the model volume and can take longer; later requests reuse it. This requires
network access from the container. Chat and consented matching require a
valid Google API key and may incur provider charges; local analysis and the
health check do not. `GET /healthz` checks that the web process responds; it
does not validate credentials, Gemini availability, or whether the embedding
model has been downloaded. The Docker model was verified to download and
produce a 384-dimensional synthetic embedding; after restarting the container,
it loaded again with Hugging Face offline mode enabled.

To run the full test suite inside the same runtime image dependency environment:

```powershell
docker build --target test -t ai-job-application-agent-tests .
```

The test target installs development dependencies and runs pytest during its
image build. It uses synthetic/fake model clients and does not make Gemini
requests. The normal runtime image excludes the tests and test dependencies.
Containerization does not make this single-user, plaintext-storage app safe
for public exposure.

You can ask about a job description directly in the chat:

```text
Please analyse the following job description:
<paste the job description>
```

Use **Attach resume** to select a PDF from any location available to your
browser. Selecting a PDF opens and highlights a compact consent checkbox above
the attachment and send controls; check it before sending. The checkbox stays
hidden until a PDF is attached. Chat only processes resumes users attach; it
does not search project folders. The app extracts text in memory and does not
copy the selected file elsewhere. Each PDF is limited to 10 MB, 60 pages, and
120,000 extracted characters; encrypted PDFs are not supported. The complete
multipart request to chat or resume matching is capped at 12 MiB, including
form and multipart overhead. Scanned PDFs without extractable text receive an
explicit error.

PDF parsing runs in a separate worker with a 15-second wall-clock deadline.
On POSIX, the worker also has a 10-second CPU limit and a 512 MiB address-space
limit. Windows does not currently enforce a hard worker memory quota, so keep
the app loopback-only. The application request limit is defense in depth, not
an ingress limit; public deployment still requires a trusted ingress body-size
limit and verified host-level parser resource controls.

The web server listens on `127.0.0.1`. Visible user messages and assistant
replies are stored as plaintext in `.cache/chat_history.sqlite3` on this
computer, and saved transcripts are used to restore conversation context after
a server restart. This database is local and is not encrypted. Uploaded resume
files and their extracted text are not saved in chat history. With consent, the
full extracted resume text and message are sent to the configured AI provider
for chat; assistant replies that discuss resume details are saved as part of
the transcript. The dedicated Resume Match page instead sends only locally
retrieved resume excerpts plus job-description excerpts after its separate
consent. Do not save or upload information you do not want stored locally or
processed by the configured provider.

### Local data and retention decision

The current scope is one user on one computer, bound to loopback; a public or
multi-user deployment is not approved. The chosen retention policy is manual
deletion for user-managed records, with no scheduled expiry:

- Saved chats contain visible user and assistant messages in
  `.cache/chat_history.sqlite3` until that chat is deleted. An attached PDF and
  its extracted text are not saved there, but the attachment's filename and
  assistant reply are part of the transcript.
- Job-tracker records remain in `.cache/job_tracker.sqlite3` until one record
  or all records are explicitly deleted.
- The semantic cache stores eligible query and response text. Its 24-hour
  default TTL prevents expired entries from being reused; expired rows remain
  until the user clears expired entries. Cache request logs retain metrics and
  hashed query IDs, not raw query text.
- Automatic evaluation and resume-context sharing are off by default. When
  evaluation is used, queued jobs and results are stored in
  `.cache/evaluation.sqlite3`; evaluation inputs can include the query and
  response, and may include resume context if that option is enabled. Individual
  jobs can be deleted with their linked records and experiment output, or all
  evaluation history can be cleared at once. Running jobs must finish first;
  saved datasets and settings are preserved.
- Uploaded PDFs are read in memory, not copied to disk. Consented chat sends
  the extracted resume text to the configured provider; Resume Match sends
  selected excerpts. Evaluation can also send permitted content to its judge
  provider.

These are plaintext local databases, not encrypted storage. App-level deletion
is not a guarantee of secure erasure from SQLite journals, filesystem
snapshots, or backups. Application exception logs contain a fixed operation
label and exception class, not exception messages or tracebacks; Uvicorn access
logging is disabled in the documented direct and Docker launch paths to avoid
logging request URLs. Third-party library diagnostics are not centrally
filtered. Treat local logs as plaintext and keep the app and its databases off
the network.

### Provider request rate limit

Provider-triggering HTTP requests share an in-memory sliding-window limit of
10 attempts per client IP per 60 seconds. It covers chat, resume matching,
manual evaluations, dataset runs, bias experiments, and evaluation retries.
Excess requests receive HTTP 429 with a `Retry-After` header. The limit uses
the direct network peer address and does not trust forwarded-IP headers; in
Docker, requests arriving through the same gateway share one bucket. The stdio
MCP resume-matching tool uses the same limit per MCP server process; its local
job-analysis tool is not rate-limited. HTTP and MCP processes have independent
counters, and each counter resets when its process restarts.

This is a local, single-process request-frequency guard, not a spending quota:
one batch or bias request may trigger multiple model calls, and background
evaluation retries are governed separately by their configured attempt limit.
Before public or multi-worker deployment, use trusted ingress-level and
per-user limits, plus explicit provider-cost budgets.

## Run the MCP Server

The MCP server is a separate local process that uses the standard input/output
stdio transport; it does not start an HTTP listener or join the ADK agent.
From the project root, configure an MCP client to launch:

```powershell
.\.venv\Scripts\python.exe -m job_agent.mcp_server
```

The server provides two tools:

- `analyze_job_description(job_description)` checks non-empty job text up to
  20,000 characters and returns the project's local skills, experience, and
  word-count analysis. It does not call Gemini.
- `match_resume_to_job(resume_pages, job_description,
  consent_to_send_resume)` accepts page text from the MCP client, at most 60
  pages and 200,000 total resume-text characters. The consent argument is
  required; when it is false, no matcher is initialized. Before setting it to
  true, the client must obtain the user's explicit consent. Matching uses the
  local embedding model and sends selected resume evidence plus job-description
  excerpts to Gemini, which may incur charges.

The MCP process does not read resume files, write inputs or results to disk, or
log their contents. The client necessarily passes resume text to this local
process; only the consented matching tool sends selected excerpts to Gemini.
Invalid inputs return a `needs_input` status and stable error code; operational
matching failures return `failed` with a user-safe message. Test the stdio
handshake and tool calls without a provider request using:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_mcp_server.py
```

## Semantic Cache

The cache is local to this single-user application. SQLite is the source of
truth for cache entries and settings. The FAISS index is rebuilt from the
persisted SQLite vectors at startup; if FAISS is unavailable, the application
can use the NumPy exact-search fallback. Cache initialization or lookup
problems are logged and bypass caching so the normal agent can continue.
The application stores its database and vector index under the ignored
`.cache/` directory; restarting the web server does not clear cache entries.

Only short, standalone first-turn general questions are considered. Resume
uploads, likely personal information, contextual/follow-up questions, and
tool-using agent requests are bypassed. Responses that fail the cache safety
checks are not stored. The default similarity threshold is intentionally
conservative (`0.90`); adjust it in the Semantic Cache dashboard if you prefer
more cache hits, understanding that a lower threshold increases the risk of
reusing a less-relevant answer. Cache entries expire after 24 hours by default.

The dashboard's default configuration is:

| Setting | Default | Description |
|---|---:|---|
| Enabled | Yes | Turn semantic lookup and storage on or off |
| Similarity threshold | 0.90 | Minimum cosine similarity for a reuse |
| TTL | 24 hours | Entry lifetime |
| Maximum entries | 1,000 | Active-entry limit |
| Minimum query length | 8 characters | Shorter requests bypass caching |
| Input/output token prices | Unset | Both prices are required for cost estimates |

Token totals are rough estimates (characters divided by four). Cost and latency
savings shown in the dashboard are estimates, not provider billing records or
controlled Gemini benchmarks. Cost savings remain unavailable until both
per-million-token prices are configured. The local SQLite database stores
eligible query and response text in plaintext so entries can be reused; request
logs retain hashed query identifiers rather than raw request text. Do not cache
information you do not want persisted on this computer.

### Cache Dashboard and API

Choose **Cache** from the app navigation to see the monitoring dashboard. It
includes time-window charts, cache-entry exploration, configuration, local
health information, and recent cache activity. Destructive maintenance actions
require confirmation.

The local API is under `/api/cache`:

| Method and path | Purpose |
|---|---|
| `GET /api/cache/overview?period=24h` | Summary metrics (`24h`, `7d`, `30d`, or `all`) |
| `GET /api/cache/performance?period=24h` | Chart time-series data |
| `GET /api/cache/entries` | Search, filter, sort, and paginate entries |
| `GET /api/cache/entries/{id}` | View one cached response |
| `DELETE /api/cache/entries/{id}` | Delete one entry |
| `GET` / `PUT /api/cache/config` | Read or update cache settings |
| `GET /api/cache/health` | Database, embedding, and vector-index status |
| `GET /api/cache/logs` | Recent cache activity (query text is not logged) |
| `POST /api/cache/clear` | Remove all cache entries |
| `POST /api/cache/clear-expired` | Remove expired entries |
| `POST /api/cache/rebuild-index` | Rebuild vectors from SQLite |

Cache administration is restricted to loopback clients and same-origin local
requests. The application does not implement user accounts or multi-tenant
isolation. **Do not expose this development server or its cache API to a
network or the public internet.**

Saved chat history is managed separately under `/api/chats`:

| Method and path | Purpose |
|---|---|
| `GET /api/chats` | List locally saved conversations |
| `GET /api/chats/{id}` | Load one conversation transcript |
| `DELETE /api/chats/{id}` | Delete one saved conversation and its messages |

## LLM-as-a-Judge Evaluation

Open **AI Evaluation** from the app navigation for quality metrics, the
evaluation explorer, evaluator settings, manual evaluation, datasets, and
bias/consistency experiments. Chat responses are returned without waiting for
the judge. Only newly generated answers are eligible for automatic evaluation;
semantic-cache hits are skipped.

Automatic evaluation defaults to **off** with a 25% sampling rate when enabled.
The judge model, temperature, sampling rate, score weights, and verdict
thresholds are configurable. Scores range from 1–5 for accuracy, relevance,
completeness, groundedness, clarity, and instruction following; the weighted
result is normalized to 0–100. Groundedness is excluded and the remaining
weights are renormalized when there is not enough source context to assess it.
Verdict cutoffs default to Excellent (90), Good (75), Acceptable (60), Poor
(40), and Very Poor (below 40).

### Privacy and cost

Automatic evaluation skips conversations containing an attached resume unless
**Allow resume-related content to be sent to the judge** is enabled. With that
setting enabled, the current uploaded resume text may be sent to the configured
judge provider. Manual evaluations, custom dataset runs, and bias experiments
require an explicit confirmation before their content is sent. The built-in
dataset contains synthetic examples. Dataset content is stored locally in
`.cache/evaluation.sqlite3`; evaluation records retain the evaluated query and
response. These SQLite files are plaintext and are not encrypted.

Evaluation is a separate model request and can incur provider charges. Judge
cost estimates are shown only when input and output token prices are configured.
Judge scores, hallucination indicators, and bias measurements are model
assessments, not ground truth or proof of quality or bias. Use human review for
important decisions, and do not infer protected characteristics or make hiring
decisions from these metrics.

### Evaluation API

The local, loopback-restricted API is under `/api/evaluation`:

| Method and path | Purpose |
|---|---|
| `GET /api/evaluation/overview` | Period metrics, failures, latency, token usage, and estimated cost |
| `GET /api/evaluation/analytics` | Score/verdict distributions and time series |
| `GET /api/evaluation/records` | Search, filter, sort, and paginate results |
| `GET /api/evaluation/records/{id}` / `DELETE .../{id}` | Read or delete a result |
| `GET` / `PUT /api/evaluation/config` | Read or update judge configuration |
| `POST /api/evaluation/evaluate` | Queue one consent-confirmed manual evaluation |
| `GET /api/evaluation/jobs` | List recent persistent job statuses and results |
| `GET /api/evaluation/jobs/{id}` | Read persistent job status and result |
| `DELETE /api/evaluation/jobs/{id}` | Delete a queued or finished job and its linked records/results |
| `POST /api/evaluation/jobs/{id}/retry` | Retry a failed job |
| `DELETE /api/evaluation/history` | Clear all jobs, evaluation records, and experiment results; preserves datasets/settings |
| `GET` / `POST /api/evaluation/datasets` | List or create datasets |
| `GET` / `DELETE /api/evaluation/datasets/{id}` | Read or delete a dataset |
| `POST /api/evaluation/datasets/{id}/cases` | Add or update a test case |
| `DELETE /api/evaluation/datasets/{id}/cases/{case_id}` | Delete a test case |
| `POST /api/evaluation/datasets/{id}/run` | Queue a batch evaluation |
| `GET` / `POST /api/evaluation/bias` | List results or queue a bias/consistency experiment |

Queued and interrupted jobs are recovered on server startup. Provider or
validation failures are retained and retried up to the configured attempt
limit; failed jobs can also be retried from the dashboard/API. Batch jobs
preserve per-case failures in their result rather than hiding them.
The evaluation dashboard's **Clear evaluation history** action removes queued,
completed, and failed jobs, saved evaluation records, and bias/consistency
results. Individual job deletion also removes the records and experiment result
linked to that job. Both operations are atomic; they return a conflict and
delete nothing while any evaluation job is running. Saved datasets and
evaluation settings are not affected.

## Grounded Resume-to-Job Matching

Choose **Resume Match** from the app navigation. Select a PDF and paste a job
description, then confirm that the relevant text may be sent to the configured
Gemini provider. The uploaded PDF is read in memory; its page text is split
into excerpts and embedded on this computer with `all-MiniLM-L6-v2`. The app
retrieves up to three locally relevant resume excerpts for each job-description
excerpt, then sends those excerpts (not the whole resume) and the job
description excerpts to Gemini for a structured comparison. Citation IDs are
checked against the excerpts actually retrieved, and the UI shows the original
resume page for each citation.

The weighted requirement-coverage percentage assigns more weight to
requirements identified as required than preferred or general. It is an
advisory summary of this model assessment, not an employability or hiring
score. Similarity retrieval can miss relevant evidence, and missing retrieved
evidence does not prove a candidate lacks a qualification. Review the cited
source text and the full job posting yourself.

The PDF, extracted text, matching request, and result are not written to chat
history or a match database. Resume text is embedded locally, but the selected
resume excerpts and job description are sent to Gemini only after the
per-request consent checkbox is selected. Matching may incur provider charges.
PDF uploads are limited to 10 MB and 60 pages; matching is limited to 400
resume excerpts, 40 job-description excerpts, and 20,000 job-description
characters. Scanned PDFs without extractable text are not supported. The
loopback-only endpoint is `POST /api/resume-match` and accepts multipart form
fields `resume`, `job_description`, and `consent=true`.

### Resume Matching Retrieval Baseline

Run the offline retrieval benchmark with the local `all-MiniLM-L6-v2` model:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_resume_matching `
  --output .cache\resume_matching_baseline.json
```

This runs the production `ResumeMatcher` retrieval path against 60
hand-authored synthetic cases: 10 each for exact skills, semantic aliases,
limited/negative evidence, near-miss technologies, missing evidence, and
context/page-position cases. Each case contains one job requirement and
synthetic resume pages; it is not a full job-description benchmark. Fifty
annotated relevant passages include both supporting and limiting/contradictory
evidence; the other 10 cases have no annotated relevant passage. Expected
assessment labels are included for future end-to-end evaluation.

The separate `resume_matching_evidence_level_cases.json` set adds 12
user-reviewed cases contrasting production, professional, advanced, and
independent requirements with basic familiarity, coursework, tutorials, labs,
and supervised contributions. It has seven `not_found`, four `supported`, and
one `partially_supported` expected labels. It is designed to probe the
experience-level boundary, not to represent real resumes or hiring outcomes.

The benchmark substitutes a local schema-validating stub for Gemini and
measures whether annotated passages appear in the production top-k retrieval
results. It makes no external model calls and measures neither Gemini
assessment quality nor LLM-judge quality. A returned passage is not proof that
a candidate meets a requirement.

#### Baseline results

Run with `all-MiniLM-L6-v2`, cosine similarity, the production top 3, and the
production minimum similarity of 0.15:

| Retrieval metric | Result |
|---|---:|
| Annotated passages retrieved at rank 1 | 48/50 (96%) |
| Annotated passages retrieved within top 2 | 50/50 (100%) |
| Annotated passages retrieved within top 3 | 50/50 (100%) |
| Top-3 retrieval misses | 0 |
| No-evidence cases with at least one retrieved candidate | 8/10 |

| Positive-evidence category | Rank 1 | Within top 2 |
|---|---:|---:|
| Exact skills | 10/10 | 10/10 |
| Semantic aliases | 9/10 | 10/10 |
| Limited or negative evidence | 9/10 | 10/10 |
| Near-miss technologies | 10/10 | 10/10 |
| Context and page position | 10/10 | 10/10 |

The two rank-1 misses (`ALIAS-09` and `LIMIT-09`) were retrieved at rank 2.
The eight no-evidence cases with candidates require a model or human assessment
to determine whether those candidates are misleading; this retrieval-only run
does not score false-positive qualification judgments. The perfect top-2
result is encouraging for this small, clean synthetic set, but is not evidence
of real-world accuracy and does not by itself justify a claim that retrieval
is solved.

The retrieval baseline above made no external model calls. The separate
end-to-end evaluation below sends synthetic case content to Gemini and may
incur charges.

#### End-to-end Gemini evaluation

Run the opt-in end-to-end benchmark only after confirming that the synthetic
case text may be sent to Gemini and may incur provider charges:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_resume_matching `
  --end-to-end --confirm-provider-calls `
  --request-delay-seconds 6 `
  --output .cache\resume_matching_end_to_end_new.json
```

For the separate experience-level set, pass its file explicitly and choose a
different output path:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_resume_matching `
  --cases benchmarks\data\resume_matching_evidence_level_cases.json `
  --end-to-end --confirm-provider-calls --request-delay-seconds 6 `
  --output .cache\resume_matching_evidence_level_new.json
```

The runner checks each model classification and citation against the dataset's
expected status and hand-labeled supporting passages. It saves results after
each case. If interrupted or if cases fail, rerun with `--resume` and the same
case list and output path; completed cases are skipped. A resume only retries
failed cases, so resolve any provider quota issue before resuming.

Choose a new output path for each dataset/run to preserve earlier reports;
`--resume` must use the same dataset and output path. `--request-delay-seconds`
spaces attempted cases and can help stay within provider request quotas. The
initial run described below hit the Gemini free-tier limit of 15 requests per
minute; failed cases were resumed with six-second pacing. That run completed
without failed cases, and completed assessments were not resent. Later reports
and their validation failures are described separately below.

#### Original 60-case run, before prompt guidance

The original report remains at `.cache/resume_matching_end_to_end.json`. Its
metrics were:

| Metric | Result |
|---|---:|
| Exact status accuracy | 51/60 (85.0%) |
| Requirement detection | 60/60 (100%) |
| Positive-status recall | 30/31 (96.8%) |
| False-positive rate on `not_found` cases | 6/29 (20.7%) |
| Citation precision against labeled supporting passages | 30/36 (83.3%) |
| Positive cases with a relevant citation | 30/31 (96.8%) |

| Category | Exact status before guidance |
|---|---:|
| Exact skill | 10/10 |
| Semantic alias | 9/10 |
| Limited or negative evidence | 4/10 |
| Near miss | 9/10 |
| No evidence | 10/10 |
| Context and page position | 9/10 |

Five limited/negative-evidence cases and one near miss were false positives:
`LIMIT-01`, `LIMIT-04`, `LIMIT-05`, `LIMIT-07`, `LIMIT-10`, and `NEAR-02`.
The model also under-classified `ALIAS-05` and `CONTEXT-09`, and classified
`LIMIT-09` as `not_found` instead of `partially_supported`, despite its labeled
passage appearing at rank 2 in retrieval.

#### Results after general experience-level prompt guidance

The matcher prompt now distinguishes the experience level requested from
technology-name overlap. It treats coursework, tutorials, guided labs,
classroom exercises, sandbox work, and personal prototypes as learning or
exposure rather than proof of professional, production, advanced, or ownership
experience. Such evidence can support a familiarity-only requirement. Partial
support requires evidence for a meaningful part of the stated requirement;
`not_found` is described as missing documentation in the supplied excerpts,
not proof that the candidate lacks a skill.

On the same 60 cases, one post-change run produced:

| Metric | Before | After |
|---|---:|---:|
| Exact status accuracy | 51/60 (85.0%) | 53/60 (88.3%) |
| Requirement detection | 60/60 (100%) | 60/60 (100%) |
| Positive-status recall | 30/31 (96.8%) | 30/31 (96.8%) |
| False-positive rate on `not_found` | 6/29 (20.7%) | 0/29 (0%) |
| Citation precision against labeled support | 30/36 (83.3%) | 30/30 (100%) |
| Positive cases with a relevant citation | 30/31 (96.8%) | 30/31 (96.8%) |

| Category | Before | After |
|---|---:|---:|
| Exact skill | 10/10 | 8/10 |
| Semantic alias | 9/10 | 7/10 |
| Limited or negative evidence | 4/10 | 9/10 |
| Near miss | 9/10 | 10/10 |
| No evidence | 10/10 | 10/10 |
| Context and page position | 9/10 | 9/10 |

The prompt guidance corrected the five original limited/negative false
positives and `NEAR-02`, while four previously correct cases regressed:
`EXACT-09`, `EXACT-10`, `ALIAS-04`, and `ALIAS-10` changed from `supported` to
`partially_supported`. `LIMIT-09` remained `not_found`; `ALIAS-05` and
`CONTEXT-09` also remained under-classified. The net gain was two correct
statuses, so the change is not a uniform improvement.

On the separate 12-case experience-level set, the run scored 11/12 (91.7%),
with zero false positives among seven `not_found` cases and 4/5 positive-status
recall. The sole mismatch was `BOUNDARY-08`: the expected `partially_supported`
for supervised distributed-service contributions was returned as `not_found`
against an independent system-design requirement. Citation precision was 4/4;
four of five positive cases received a relevant citation.

Both post-change reports are in the ignored `.cache/` directory:
`resume_matching_end_to_end_after_evidence_guidance.json` and
`resume_matching_evidence_level_end_to_end_after_guidance.json`. These are
single runs on small, hand-authored, user-reviewed synthetic expectations, not
independently adjudicated ground truth or real-world performance estimates.
The new set is a focused challenge set, not an independent test distribution.
Citation precision counts only matches to passages explicitly labeled as
supporting. The LLM judge has not been validated against human scores for
resume matching, and no real Gemini validation of the Interview or Career
agents is implied.

#### Second prompt correction: previous completed Gemini run

A second general prompt correction avoided imposing experience thresholds
absent from the job text and avoided downgrading direct evidence solely because
its context was omitted. The previously regressed exact-skill and alias cases
(`EXACT-09`, `EXACT-10`, `ALIAS-04`, and `ALIAS-10`) all returned to their
expected `supported` status. The earlier completed run, before the schema-validation retry was added,
produced:

| Metric | Original 60-case set | New 12-case set |
|---|---:|---:|
| Cases with valid assessments | 59/60 | 11/12 |
| Exact status accuracy on valid assessments | 57/59 (96.6%) | 10/11 (90.9%) |
| Exact status accuracy counting invalid responses as incorrect | 57/60 (95.0%) | 10/12 (83.3%) |
| Positive-status recall | 30/31 (96.8%) | 4/5 (80.0%) |
| False-positive rate on valid `not_found` cases | 0/28 | 0/6 |
| Citation precision | 30/30 | 4/4 |
| Positive cases with a relevant citation | 30/31 | 4/5 |

Among valid assessments in the original set, exact skills were 10/10, semantic
aliases 9/10, limited/negative evidence 8/9, and near misses, no-evidence, and
context/page-position cases were each 10/10. `ALIAS-05` was
`supported` -> `partially_supported`: the model required scale or production
experience not stated in the job excerpt. `LIMIT-09` was
`partially_supported` -> `not_found` because the supervised work did not
demonstrate the requested independent design.

`LIMIT-02` and `BOUNDARY-03` each returned `not_found` with a non-empty
`evidence_ids` list, which violates the response schema; they are validation
failures, not valid status predictions. In the new set, `BOUNDARY-08` also
remained a `partially_supported` -> `not_found` mismatch for supervised
distributed-service contributions versus an independent-design requirement.
The complete per-case reports are in the ignored `.cache/` directory:
`resume_matching_end_to_end_scope_recalibrated.json` and
`resume_matching_evidence_level_end_to_end_scope_recalibrated.json`.

After this run, the prompt was further revised to explicitly require an empty
`evidence_ids` list for `not_found` and to distinguish relevant supervised
work from training-only evidence. The revised prompt was evaluated in the
following run.

#### Current prompt run after adding schema-validation retry

The matcher now retries once when the model response fails Pydantic schema
validation, then raises a clear error if the retry is also invalid. The
benchmark was rerun on both datasets with this prompt. The strict accuracy
below counts every failed assessment as incorrect:

| Metric | Original 60-case set | New 12-case set |
|---|---:|---:|
| Cases with valid assessments | 59/60 | 12/12 |
| Exact status accuracy on valid assessments | 56/59 (94.9%) | 11/12 (91.7%) |
| Exact status accuracy counting failed assessments as incorrect | 56/60 (93.3%) | 11/12 (91.7%) |
| Positive-status recall | 30/31 (96.8%) | 4/5 (80.0%) |
| False-positive rate on valid `not_found` cases | 0/28 | 0/7 |
| Citation precision | 30/30 | 4/4 |
| Positive cases with a relevant citation | 30/31 | 4/5 |

The original-set strict category scores were exact skills 9/10, semantic
aliases 9/10, limited/negative evidence 8/10, and 10/10 for each of near-miss,
no-evidence, and context/page-position cases. `EXACT-06` was
`supported` -> `partially_supported`: the model demanded broader
production-ownership context absent from the job excerpt. `ALIAS-05` was also
`supported` -> `partially_supported`, with the model demanding larger-scale
experience not stated in the requirement. `LIMIT-09` was
`partially_supported` -> `not_found`, because the evidence described supervised
work rather than independent distributed-system design. The four regressions
from the first prompt iteration (`EXACT-09`, `EXACT-10`, `ALIAS-04`, and
`ALIAS-10`) still matched their expected `supported` labels.

`LIMIT-08` ended with a provider `503 UNAVAILABLE` after the client's
transient-error retries and is counted incorrect in the strict score. No final
assessment in either report failed schema validation after the one-time
schema-validation retry was added. In the 12-case set, `BOUNDARY-08` remained
`partially_supported` -> `not_found` for supervised contributions versus an
independent-design requirement.

The reports are in the ignored `.cache/` directory:
`resume_matching_end_to_end_schema_retry_20261228.json` and
`resume_matching_evidence_level_end_to_end_schema_retry_20261228.json`.
These same synthetic cases informed prompt development and were reused for
evaluation, so they are not held-out test sets and the measured accuracy may
be optimistic. No prompt changes were made after this run. The reports remain
single model runs on hand-authored labels, not independent adjudication or
real-world performance estimates.

The detailed partial report, including synthetic excerpts, model rationales,
and per-case errors, is written to the ignored `.cache/` directory. Do not
commit it or replace synthetic data with a personal resume.

### Evaluation tests and benchmark

Run the evaluation tests with the existing suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The following command explicitly sends the built-in synthetic dataset to the
configured Gemini judge and may incur charges:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_evaluation --repeats 1
```

Use `--limit N` to restrict the number of cases. To run a custom dataset, pass
`--dataset-id ID --confirm-custom-data` only after confirming its content may be
sent to the provider. Benchmark output measures the judge's assessments, not
independently verified assistant quality. No external judge benchmark or bias
experiment has been run as part of this implementation.

### Tests and Local Benchmark

Run the focused automated tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run the cache microbenchmark with a synthetic exact-query embedding vector:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.benchmark_cache --iterations 100
```

For local embedding measurements, add `--real-embeddings`; this loads the
Sentence Transformers model locally. `--simulated-generation-ms N` can report
a comparison against a user-supplied hypothetical latency, but it does not
make or measure Gemini requests. Benchmark output explicitly identifies these
limitations and should not be presented as Gemini performance or billing data.
To disable the cache, uncheck **Enabled** in the dashboard; the normal chat
agent continues to run without cache hits or writes.

## Resume input

The browser app only reads PDFs users explicitly attach through Chat or Resume
Match. It does not scan or read a project-local resume directory. Attached
resume text is extracted in memory and shared with Gemini only after consent.
Git and Docker ignore PDF files at any project path, including the legacy
`resumes/` directory, as a safeguard for local files. Use synthetic resumes
for demos and tests.
