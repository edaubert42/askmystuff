# askmystuff: design

## Question

Ask a question about one of your devices, get an answer that cites the manual and the page.
Behind it, one measured question: **does a device manual still need RAG when the whole manual fits in the prompt?**
askmystuff answers it with numbers (correctness, latency, cost) on a fixed set of reference questions.

## Two answer modes

| Mode | What goes into the prompt |
|---|---|
| `rag` | The 5 best chunks of the selected device's manual (hybrid search) |
| `full` | The whole manual of the selected device, no retrieval |

Both must answer only from the manual, cite `[manual, page]`, and say "not found in the manual" otherwise.

## Devices

Eight real devices with a French PDF manual from the manufacturer:
phone (Samsung Galaxy S25), laptop (Lenovo ThinkPad P1 Gen 7), TV (Philips Ambilight TV 8501),
soundbar (Philips TAB5201), Bluetooth speaker (Bose SoundLink Micro),
Bluetooth headphones (Bose QuietComfort Ultra), printer (Epson EcoTank ET-2830), car (Dacia Duster 2024).
Two pairs are close on purpose (TV / soundbar: same brand, HDMI eARC, remote; speaker / headphones: same brand, same app): they test that retrieval stays within the selected device.
The car manual (300+ pages) is where `full` gets expensive or overflows.

The repository holds the manuals' links (`data/manuals.yaml`) and a download script, never the PDFs.

## Architecture

```
  page (HTML, served by API)     backend (FastAPI)              data
 ┌─────────────────────────┐   ┌──────────────────────────┐   ┌───────────────────┐
 │ devices, question,      │──▶│ POST /ask                │──▶│ Postgres+pgvector │
 │ answer with page link   │◀──│ 1. filter by device      │◀──│ devices           │
 └─────────────────────────┘   │ 2. hybrid search (RRF)   │   │ documents         │
                               │ 3. LLM answer + citations│   │ chunks            │
                               └────────────┬─────────────┘   └───────────────────┘
                                            ▼ one trace per question
                                        Langfuse

 offline: fetch_manuals → ingest → eval
```

- **Ingestion**: PyMuPDF text per page, language detected per page, French pages kept. One chunk per page (a long page is split and keeps its number), section title prepended when found.
- **Retrieval**: pgvector similarity + Postgres full-text search (`french` config, needed for error codes such as `E21`), fused with reciprocal rank fusion, filtered by device, top 5.
- **Models**: one interface, `llm.complete()`, with two backends: the Claude CLI (development, CI evaluation) and the Gemini API (public demo, reference benchmark run). Embeddings come from Google's multilingual embedding model.
- **Storage**: Postgres + pgvector in Docker locally and in CI; Railway hosts the demo database (pgvector). Same SQL everywhere.
- **Tracing**: one Langfuse trace per question, one span per stage (embed, search, model), with tokens and cost; off when its keys are not set.

## Evaluation

- **Reference set**: 200 questions, 25 per device: single-page, two-page, no-answer (must refuse), and cross-device traps.
  Questions are drafted by an LLM together with an exact quote from the expected page; a script rejects any question whose quote is not on that page; a human checks a random sample of 10.
- **Metrics**: recall@5 (expected page among retrieved chunks), correctness and faithfulness (LLM judge from another model family than the answering model, checked by hand on 10 answers), correct refusals, median latency, median cost.
- **In CI**: every pull request that touches ingestion, retrieval or prompts runs a 15-question subset and posts the difference with `main`. A drop in recall@5 or correct refusals fails the check.
- **Reference run**: one full run of both modes with the demo's model, published in `eval/results/` and in the README.
- With 200 questions, a difference of a few points is noise; results say so.

## Demo

- Fixed devices, `rag` mode only; `full` is shown through its measured results.
- Rate limit per visitor (10 questions per hour), token cap per answer, budget alerts.
- One HTML page served by FastAPI (no frontend build): device picker, question, answer with page links, timings and cost.
- Deployed on Railway from `main` (Dockerfile), with a health check.

## How it is built

Coding agents build askmystuff from GitHub issues: each issue has acceptance criteria, an agent writes tests then code and opens a pull request, a reviewer agent reviews it, and CI, including the evaluation, decides what can merge.

## Agent

- A tool loop written without a framework: the model calls `list_devices` and `search_manual(device, query)` until it answers, with a turn cap. Same citations and refusal rules as `ask`.
- Memory: the devices the user said they own, kept in the database and given to the agent.
- An MCP server exposes `list_devices` and `search_manual`.
- 5 prompt-injection tests: instructions hidden in a question or in a manual's text do not change what the agent does.
- Trajectory evaluation: on reference questions, the agent calls the right tool with the right device.

## Out of scope

Books, adding devices from the public demo, live `full` mode in the demo, a React frontend, LangChain or LangGraph, Azure.
