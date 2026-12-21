# askmystuff

Ask a question about one of your devices, get an answer that cites the manual and the page.

askmystuff also measures one question: **does a device manual still need RAG when the whole manual fits in the prompt?**

Work in progress: the results (correctness, latency, cost) will be published here. [Status](#status) says what is built today.

**Contents:** [Why](#why) · [The comparison](#the-comparison) · [The devices](#the-devices) · [How it will be measured](#how-it-will-be-measured) · [Architecture](#architecture) · [Layout](#layout) · [Status](#status) · [Run it locally](#run-it-locally) · [Deploy](#deploy) · [How it is built](#how-it-is-built) · [Out of scope](#out-of-scope)

## Why

Context windows now hold a whole user manual. For a question about one device, retrieval may be an extra system to build, tune and debug for no gain. It may also still win on cost, on latency, or on a 300-page manual. askmystuff measures it: the same questions, the same manuals, the same model, two ways to build the prompt.

## The comparison

| Mode | What goes into the prompt |
|---|---|
| `rag` | The 5 best chunks of the selected device's manual (hybrid search) |
| `full` | The whole manual of the selected device, no retrieval |

Both modes must answer only from the manual, cite `[manual, page]`, and say "not found in the manual" otherwise.

## The devices

Eight real devices, each with the French PDF manual of its manufacturer. The repository holds the links (`data/manuals.yaml`) and a download script, never the PDFs.

| Device | Model | Why it is in the set |
|---|---|---|
| Phone | Samsung Galaxy S25 | |
| Laptop | Lenovo ThinkPad P1 Gen 7 | |
| TV | Philips Ambilight TV 8501 | close pair with the soundbar: same brand, HDMI eARC, remote |
| Soundbar | Philips TAB5201 | |
| Bluetooth speaker | Bose SoundLink Micro | close pair with the headphones: same brand, same app |
| Bluetooth headphones | Bose QuietComfort Ultra | |
| Printer | Epson EcoTank ET-2830 | |
| Car | Dacia Duster 2024 | over 300 pages: where `full` gets expensive or overflows |

The two close pairs test that retrieval stays within the selected device.

## How it will be measured

- **40 reference questions**, 5 per device: an answer on one page, an answer across two pages, no answer in the manual (the model must refuse), and cross-device traps. Each question comes with an exact quote from the expected page, and a script rejects it when the quote is not on that page. A human checks a random sample of 10.
- **Metrics**: recall@5 (the expected page is among the retrieved chunks), correctness and faithfulness of the answer, correct refusals, median latency and median cost per answer.
- **The judge** of correctness and faithfulness is a model from another family than the one that answers, and 10 of its verdicts are checked by hand.
- **In CI**: a pull request that touches ingestion, retrieval or prompts runs 15 of the questions and posts the difference with `main`. A drop in recall@5 or in correct refusals fails the check.
- **Reference run**: one full run of both modes with the demo's model, published in `eval/results/` and here.
- With 40 questions, a difference of 1 or 2 points is noise, and the results will say so.

## Architecture

This is the design. [Status](#status) says which parts exist.

```mermaid
flowchart LR
    P["Page<br/>device, question, answer with page links"] --> A["POST /ask<br/>FastAPI"]
    A --> F["1. Filter by device"]
    F --> H["2. Hybrid search<br/>pgvector + full-text, RRF"]
    H --> L["3. llm.complete()<br/>answer with citations"]
    H <--> D[("Postgres + pgvector<br/>devices, documents, chunks")]
    L --> T["Langfuse<br/>one trace per question"]
    M["fetch manuals"] --> I["ingest"] --> D
    D --> E["eval<br/>40 questions, both modes"]
```

- **Ingestion**: PyMuPDF text per page, language detected per page, French pages kept. One chunk per page (a long page is split and keeps its number), with the section title in front when one is found.
- **Retrieval**: pgvector similarity and Postgres full-text search with the `french` configuration, fused with reciprocal rank fusion, filtered by device, top 5. Full-text search is there for exact strings such as the error code `E21`.
- **Models**: one interface, `llm.complete()`, with two backends chosen by `ASKMYSTUFF_LLM`: the Claude CLI (development and CI) and the Gemini API (public demo and reference run). No other module calls a provider SDK. Embeddings come from Google's multilingual embedding model.
- **Storage**: Postgres with pgvector, in Docker locally and in CI, on Railway for the demo. Same SQL everywhere.
- **Tracing**: one Langfuse trace per question, one span per stage (embed, search, model), with tokens and cost.
- **Demo**: fixed devices, `rag` mode only, `full` shown through its measured results. One HTML page served by FastAPI, 10 questions per hour per visitor, a token cap per answer.
- **Agent**, after the comparison: a tool loop written without a framework, where the model calls `list_devices` and `search_manual(device, query)` until it answers. The same two tools are exposed by an MCP server. Five prompt-injection tests check that instructions hidden in a question or in a manual's text change nothing.

## Layout

The stages of `src/askmystuff/`. A stage with more than one file is a folder; new code goes in the folder of its stage.

```text
src/askmystuff/
├── fetch.py     downloads the manuals listed in data/manuals.yaml, with their checksums
├── db/          Postgres connection, migrations, the devices, documents, chunks schema, the list of devices; every SQL statement of the API (the demo's list of devices, whether a device exists, the health check)
├── llm/         llm.complete() and embeddings: Claude CLI and Gemini backends, prices
├── tracing.py   one Langfuse trace per question, one span per stage; off without its keys
├── ingest/      PDF pages to chunks and embeddings in the database: French pages, one chunk each
├── retrieval/   hybrid search, pgvector and full-text fused with RRF, by device; a whole manual
├── ask/         the rag and full modes, the prompt, the answer with citations, the device of a question (found when none is given, or the devices to choose from), the command line
├── agent/       the tool loop over list_devices and search_manual, its prompt, the command line
├── mcp_server.py the MCP server exposing list_devices and search_manual over stdio
├── api/         FastAPI: /devices, POST /ask with a rate limit, /health, routes only (no SQL: a test fails on `.execute(`); /benchmark draws the latest `eval/results/*.jsonl` as SVG bars (benchmark.py, the one reader of the results); the home page's strip of the whole manual against rag comes from the same file (race.py); static/ holds the page (HTML, CSS, JS), nothing loaded from outside, except Spotify's preview embed after a click on the ragga button
└── eval/        the judge of correctness and faithfulness, the check of the reference questions, recall@5 of the retrieval, the benchmark of rag against full and its table, the agent's trajectory; planned: the other metrics
```

A stage imports only the lines below its own; stages on one line do not import each other:

```text
api | eval
ask | agent | mcp_server
retrieval | ingest
db | llm | fetch
tracing
```

CI enforces it: `lint-imports` checks these layers and that no package has an import cycle (`pyproject.toml`), ruff forbids imports inside functions, and `tools/structure.py` caps a Python file at 300 lines, a test file at 600 lines (a file already over would be frozen at its size in `FROZEN_TESTS`; none is), a folder at 10 modules, and fails when a stage is missing from the tree above. A change to the layout updates this section in the same pull request.

## Status

- [x] One model interface, `llm.complete()`, with the Claude CLI and the Gemini API behind it, and the cost of each call
- [x] Manuals downloaded from the links in `data/manuals.yaml`, with a manifest of checksums, sizes and page counts
- [x] A Postgres with pgvector for the tests, as a `docker compose` service locally and a service in CI, with the devices, documents and chunks schema and its migrations
- [x] The agent workflows that build the project (see [How it is built](#how-it-is-built))
- [x] Ingestion: each manual becomes one chunk per French page, with its section and its embedding
- [x] Hybrid search: the 5 best chunks of a device's manual, vector and full-text fused by RRF
- [x] `python -m askmystuff.ask "question" --device SLUG [--mode full]`: an answer from the manual citing `[slug p.N]`, or `NOT_FOUND`, with tokens, cost and timings (needs ingested manuals)
- [x] One Langfuse trace per question (`embed`, `search`, `model` spans, tokens and cost), off without `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`
- [x] `POST /ask` and the demo page: `uv run uvicorn askmystuff.api:app`, 10 questions per hour per client
- [x] A question with no device chosen: the page's "Auto" finds the device, says which, and asks which one when the question fits several manuals
- [x] An LLM judge of each answer's correctness and faithfulness, from the other model family, checked by hand with `eval/JUDGE_CHECK.md`
- [x] 40 reference questions in `eval/questions.jsonl` (5 per device) and the 15 of CI in `eval/ci_subset.txt`; `uv run python -m askmystuff.eval.check_questions` checks each quote on its page
- [x] `uv run python -m askmystuff.eval.retrieval [--subset ci]`: recall@5 overall and per question type, for the hybrid, vector-only and full-text-only searches, written to `eval/results/<date>-retrieval.json` and `.md` (needs ingested manuals)
- [x] `uv run python -m askmystuff.eval.run --mode rag --mode full [--subset ci] [--resume EARLIER.jsonl] [--compare EARLIER.jsonl]`: asks every question, judges it, writes `eval/results/<date>-<backend>.jsonl` and the table next to it (correctness, faithfulness, correct refusals, recall@5, latency, cost; a manual too long for `full` is `context_overflow`); `--resume` completes an interrupted run, asking only what it lacks or what failed; `--compare` prints the differences and exits 1 when recall@5 or correct refusals dropped, `--comment comment.md` writes the pull request's comment; the CI baseline and when to refresh it: [eval/README.md](eval/README.md) (needs ingested manuals)
- [x] `GET /benchmark`: bar charts of `rag` against `full` (correctness, correct refusals, median latency and cost, recall@5) from the latest `eval/results/*.jsonl`, linked from the home page
- [ ] The reference run of both modes
- [x] An MCP server over stdio: `list_devices` and `search_manual(device, query)`
- [x] `python -m askmystuff.agent "question"`: a tool loop without a framework over `list_devices` and `search_manual`, at most 6 tool calls, with the citations and refusals of `ask`
- [x] The agent's memory: with `--user ID`, `remember_device` and `my_devices` keep the devices the user owns in `user_devices`, and each run starts knowing them
- [x] Five prompt-injection tests for `ask` and the agent, against the real model (`tests/injection/`); excerpts, questions and tool results reach the prompt in tags their text cannot close
- [x] The agent's trajectory evaluation: `uv run python -m askmystuff.eval.trajectory [--subset ci]` asks the agent each reference question with its device named, scores whether it searched that device's manual and no other, and the number of steps, in `eval/results/<date>-trajectory.json` and a table

## Run it locally

Needs [uv](https://docs.astral.sh/uv/), Docker and a Gemini API key. Answers come from the Claude CLI, signed in, or from Gemini with `ASKMYSTUFF_LLM=gemini` in `.env`.

```bash
git clone https://github.com/edaubert42/askmystuff.git && cd askmystuff
cp .env.example .env    # then set GOOGLE_API_KEY in it
docker compose up -d --wait db
uv run --env-file .env sh -c 'python -m askmystuff.fetch && python -m askmystuff.db migrate && python -m askmystuff.ingest'
uv run --env-file .env uvicorn askmystuff.api:app    # http://127.0.0.1:8000
```

The fourth command downloads the 8 manuals to `data/pdf/`, creates the tables, then chunks and embeds each page. `uv run --env-file .env pytest` runs the tests.

Tests marked `live` call the real model and are skipped unless `ASKMYSTUFF_LIVE=1`: `ASKMYSTUFF_LIVE=1 uv run pytest -m live` runs the prompt-injection cases with the backend of `ASKMYSTUFF_LLM`.

On Gemini's free tier, `ingest` waits out the embedding quota per minute (100 texts); the quota per day (1,000 texts, seen on 2026-12-17) is under the 8 manuals' 1,050 or so pages, so the last manual waits for the next day.

`fetch` skips a manual whose file still matches its checksum, and one failing download does not stop the others. `ingest [slug ...]` replaces the chunks of the manuals it is given (all by default), each in one transaction. `migrate` applies the SQL files of `src/askmystuff/db/migrations/` not yet applied. The database tests need `DATABASE_URL`: each creates and drops its own database on that server. `cp .env.example .env` lists the settings: `ASKMYSTUFF_LLM` (`claude_cli` or `gemini`), `GOOGLE_API_KEY`, `DATABASE_URL`, and the optional `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`.

### The demo page

`uv run uvicorn askmystuff.api:app` serves the page at `http://127.0.0.1:8000/`, with `GET /devices`, `POST /ask {question, device?}` (without `device` it is detected, or `{choose: [slug, ...]}` comes back) and `GET /health`. It needs a database that ingestion has filled and `GOOGLE_API_KEY` for the question's embedding.

The "RAG… ragga ?" button in the header opens Spotify's embed with a preview (up to 30 s) of Selah Sue's *Raggamuffin*. Nothing from Spotify loads before the click; closing the panel (second click or Escape) removes the player.

### Use the manuals from Claude Code

`uv run python -m askmystuff.mcp_server` serves `list_devices` and `search_manual(device, query)` over stdio. Each hit has its page, section and text. To add it to Claude Code, from the repository:

```bash
claude mcp add askmystuff --env DATABASE_URL="$DATABASE_URL" --env GOOGLE_API_KEY="$GOOGLE_API_KEY" -- uv run --directory "$PWD" python -m askmystuff.mcp_server
```

`search_manual` embeds the question with Google's embedding model, so it needs `GOOGLE_API_KEY`, and a database that ingestion has filled.

## Deploy

Railway builds the `Dockerfile` from `main` (`railway.json`) and checks `/health`. The container applies the migrations, then starts uvicorn on `$PORT`. Set these variables on the service:

- `DATABASE_URL`: the Postgres with pgvector, filled by `ingest`
- `GOOGLE_API_KEY`: answers and embeddings
- `ASKMYSTUFF_LLM=gemini`
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`: optional, nothing is traced without them

Locally: `docker build -t askmystuff . && docker run --network host -e DATABASE_URL -e PORT=8000 askmystuff`.

## How it is built

Coding agents build askmystuff from GitHub issues, in GitHub Actions (`.github/workflows/agent-*.yml`). I write the issues, with acceptance criteria, and the design.

```mermaid
flowchart LR
    I["Issue<br/>labeled ready-for-agent"] --> C["Coder"]
    C -- questions --> Q["Answerer"] --> C
    C --> PR["Pull request"]
    PR --> CI["CI<br/>tests, types, layout, secrets"]
    PR --> R["Reviewer"]
    PR -- "ingestion, retrieval or prompts" --> E["Evaluation<br/>15 questions against main"]
    CI -- red --> F["Fixer"]
    R -- "changes needed" --> F
    F --> PR
    R -- "changes needed, 3rd time" --> O["Me"]
    CI -- green --> M["Auto-merge"]
    R -- "ready to merge" --> M
    M -- "issues it unblocked" --> I
```

| Agent | What it does |
|---|---|
| Coder | builds an issue: one test per acceptance criterion, written first and seen failing, then the code, then a pull request |
| Answerer | answers the coder's questions when the sources settle them, and starts it again |
| Reviewer | reviews each pull request with a fresh context, and reports only what blocks a merge |
| Fixer | repairs red CI and applies the reviewer's findings |
| Learner | after a merge, may propose a new rule or check as an issue |

Sonnet does the normal issues. An issue that changes what the evaluation measures, designs a prompt or touches security goes to Opus. After a third failed review the agents stop and hand over to me.

An agent's pull request merges once CI is green and the reviewer says it is ready, unless it changes `.github/` ([ADR 0001](docs/adr/0001-auto-merge.md)). CI runs ruff, pyright, the layout checks of [Layout](#layout), pytest against a real database, a secret scan, and checks on the size and the description of the pull request (at most 200 changed lines of code, 400 of tests and 150 words; no new `# fmt: skip`).

Tests go through the public interface and touch real things: a real Postgres, real SQL, the real HTTP app. Mocks are for model calls and the network only.

## Out of scope

Books, adding devices from the public demo, a live `full` mode in the demo, a React frontend, LangChain or LangGraph.

**Read more:** [the design](docs/DESIGN.md) · [design decisions](docs/adr/).

## License

[MIT](LICENSE)
