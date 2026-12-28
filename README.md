# AI Job Application Agent

[![Tests](https://github.com/SanjeetKotarya/job-application-agent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/SanjeetKotarya/job-application-agent/actions/workflows/tests.yml)

A local, single-user job-application assistant built with Google ADK and
Gemini. It helps analyze job descriptions, review resumes, prepare for
interviews, and plan career next steps.
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/ee6f31a0-2aea-40b3-a33f-ef6a67f3e594" />


## Architecture

```mermaid
flowchart LR
    Browser["Browser UI"] --> Web["Local FastAPI app"]
    Web --> Coordinator["Google ADK coordinator"]
    Coordinator --> Agents["Resume, Job Matching, Interview, Career agents"]
    Web --> LocalData["Local SQLite data"]
    Web --> Match["Resume Match flow"]
    Match --> Retrieval["Local resume evidence retrieval"]
    Coordinator --> Gemini["Gemini provider"]
    Match -->|selected excerpts after explicit consent| Gemini
    MCPClient["MCP client"] --> MCP["Local stdio MCP server"]
    MCP --> Tools["Job analysis and resume matching tools"]
    Tools -->|matching after consent| Gemini
```

Resume content is sent to Gemini only when the user explicitly consents for
that request. See the [technical and API reference](docs/reference.md) for
implementation, privacy, and endpoint details.

## Key Results and Limitations

The resume-matching results below use hand-labeled synthetic cases:

| Evaluation | Result |
|---|---:|
| Offline retrieval: relevant passages at rank 1 | 48/50 (96%) |
| Offline retrieval: relevant passages within top 2 | 50/50 (100%) |
| Offline retrieval: top-3 misses | 0 |
| Original Gemini assessment: exact status accuracy | 51/60 (85.0%) |
| Latest 60-case run: exact status accuracy, failures counted incorrect | 56/60 (93.3%) |
| Latest 12-case experience-level run: exact status accuracy | 11/12 (91.7%) |
| False-positive rate on valid `not_found` cases, original to latest 60-case run | 6/29 (20.7%) to 0/28 |
| Citation precision, original to latest 60-case run | 30/36 (83.3%) to 30/30 |

These are small, single-run synthetic evaluations, not real-world accuracy
estimates or independent adjudication.

- The latest 60-case run had 59 valid assessments, with 56 correct; the strict
  score is 56/60 (93.3%). `LIMIT-08` ended with a provider 503 and is counted
  incorrect. Strict category scores were exact skills 9/10, aliases 9/10,
  limited/negative evidence 8/10, and 10/10 in each other category.
- All 12 experience-level cases returned valid assessments; 11/12 were
  correct. `BOUNDARY-08` was `partially_supported` -> `not_found`. Positive
  status recall was 4/5 and citation precision was 4/4.
- Other valid mismatches in the 60-case set were `EXACT-06`
  (`supported` -> `partially_supported`, with the model asking for broader
  production ownership), `ALIAS-05` (`supported` -> `partially_supported`,
  with the model asking for larger-scale experience), and `LIMIT-09`
  (`partially_supported` -> `not_found`). The four earlier exact-skill/alias
  regressions still match their expected `supported` labels.
- No final assessment failed schema validation after adding one retry; the
  remaining `LIMIT-08` error was a provider failure. The prompt was not tuned
  after this run. However, the same synthetic cases informed prompt changes
  and were reused for evaluation, so neither set is held out and the scores
  may be optimistic.
- Retrieval returned candidates in 8/10 cases with no labeled evidence, so
  retrieval alone cannot establish support. The LLM judge has not been
  validated against human scores for resume matching.

See the [full benchmark method and findings](docs/reference.md#grounded-resume-to-job-matching).

## Key Features

- Google ADK coordinator with Resume, Job Matching, Interview, and Career
  specialists, bounded execution, and request-scoped resume consent.
- Resume-to-job matching with local evidence retrieval, validated citations,
  and an advisory coverage summary—not a hiring score.
- Browser chat, saved local conversations, semantic cache, and cache dashboard.
- Optional LLM-as-a-Judge evaluations, synthetic benchmark tooling, and a
  local job tracker.
- A separate stdio MCP server for local job analysis and consent-gated
  resume matching.
- PDF size and parsing limits, loopback-restricted administration endpoints,
  and local Docker Compose support.

## Setup

This is a downloadable source repository, not a shared hosted service. Once
the repository is public, each person can clone and run a separate local
copy:

```powershell
git clone https://github.com/SanjeetKotarya/job-application-agent.git
Set-Location job-application-agent
```

Requires Python 3.10 or newer. Chat and matching features that call Gemini
require each user to provide their own Google API key. The first use of
embeddings may download the local `all-MiniLM-L6-v2` model.

From PowerShell in the project root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
if (-not (Test-Path job_agent\.env)) {
    Copy-Item job_agent\.env.example job_agent\.env
}
# Add your Google API key to job_agent\.env before using Gemini features.
python -m pip install -r requirements.txt
python web.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Install
`requirements-dev.txt` as well to run tests. Detailed Docker and feature
instructions are in the [technical reference](docs/reference.md).

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The automated tests use synthetic data and fake or mocked provider clients;
they do not make Gemini requests. The explicit Gemini benchmark commands and
their consent and cost notes are documented in the
[technical reference](docs/reference.md).

## Privacy and Safety

- The source can be public while each installation remains local: the web app
  binds to `127.0.0.1` and is not a shared public or multi-user service. Each
  checkout stores its web-app SQLite and cache files under its own `.cache/`.
  People sharing a checkout or OS account may also share access to those files.
- Chat, tracker, cache, and evaluation data are stored in local plaintext
  SQLite databases. Local deletion is not guaranteed secure erasure.
- Uploaded PDFs are read in memory, not saved by the app. Resume content is
  sent to Gemini only after explicit per-request consent; Resume Match sends
  selected excerpts rather than the whole resume.
- Each user supplies and is responsible for their own Gemini API key, quota,
  and any provider charges. Never commit `.env` files, real resumes, or local
  databases; review the Git file list before committing.
- Review the detailed [privacy and retention notes](docs/reference.md) before
  using personal data.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Project Documents

- [Technical, setup, privacy, and API reference](docs/reference.md)
- [Update log](docs/update-log.md)
- [Roadmap and handoff](docs/roadmap.md)
