# FinanceBench RAG Assistant

Ask questions about US company annual reports (10-K filings) and get answers with verified citations to the company, year and page. Evaluated on the FinanceBench benchmark.

> Portfolio project, built step by step from `PLAN.md`.

## Status

Phases 1–4, 6 (the LangGraph agent), 7 (API and web app) and 8 (monitoring and tracing) are built. Still open: a first real LangSmith trace (phase 8). The subset is 10 companies: 81 FinanceBench questions over 33 documents (10-K, 10-Q, 8-K and earnings releases), 4,499 pages, 8,616 chunks, embedded locally with `bge-small-en-v1.5` in a Chroma index.

## Results

First vector-only check on the 81 questions (top 5 chunks, before hybrid search):

| Filter | An evidence page in top 5 | Right document in top 5 |
|---|---|---|
| None | 21/81 (26%) | 68/81 (84%) |
| Company | 21/81 (26%) | 71/81 (88%) |
| Company and year, taken from the dataset (upper bound) | 28/81 (35%) | 79/81 (98%) |

Retrieval on the same questions, counting pages, with company and year filters read from the question:

| Method | Recall@5 | An evidence page in top 5 | An evidence page in top 10 |
|---|---|---|---|
| Hybrid (vector + BM25) | 35.2% | 30/81 (37%) | 41/81 (51%) |
| Hybrid + accounting terms added to the question | 58.6% | 50/81 (62%) | 60/81 (74%) |

The accounting terms were written after reading these 81 questions, so their scores are optimistic. As a check, the frozen list was tried on the other 69 FinanceBench questions, whose companies were not used: keyword search alone, with company and year taken from the dataset, went from 15/69 (22%) to 38/69 (55%) in the top 5.

Baseline answers on the 81 questions (`gemini-3.5-flash-lite`, full table in `eval/reports/baseline.md`):

| Metric | Score |
|---|---|
| Correct | 45/81 (56%) |
| Incorrect | 12/81 (15%) |
| Not found | 24/81 (30%) |
| Answers citing an evidence page | 35/57 (61%) |
| Cited pages that are evidence pages | 35/74 (47%) |

The same model wrote and graded the answers. On review, 3 of the 45 "correct" grades look too lenient. Some correct answers cite other pages that also hold the answer.

Ragas metrics for the same baseline answers (`eval/reports/ragas.md`, scored by the same model, 0 to 1):

| Metric | Score |
|---|---|
| Faithfulness: share of an answer's statements supported by the retrieved pages (57 answered questions) | 0.97 |
| Context relevance: do the retrieved pages hold what the question needs (all 81) | 0.75 |

Faithfulness is as high for wrong answers (0.96) as for correct ones (0.97): the model rarely makes things up, and its mistakes come from missing evidence or wrong reasoning over the pages it has. For 13 of the 81 questions the retrieved pages were judged not relevant at all.

### Agent against the baseline

The LangGraph agent analyses the question, searches per sub-question, company and year, checks the evidence and searches again (at most twice), does any arithmetic in Python with figures checked against the pages, then answers with verified citations. Same 81 questions, model and grader; full tables in `eval/reports/`:

| | Baseline, 5 pages | Baseline, 8 pages | Agent |
|---|---|---|---|
| Correct | 45 (56%) | 49 (60%) | **56 (69%)** |
| Incorrect | 12 (15%) | 13 (16%) | 13 (16%) |
| Not found | 24 (30%) | 19 (23%) | 12 (15%) |
| Pages read per question | 5.0 | 8.0 | 9.7 |
| An evidence page read | 50 (62%) | 59 (73%) | 60 (74%) |
| Cited pages that are evidence pages | 47% | 44% | 52% |
| Correct, 55 questions that may need a calculation | 26 | 29 | **39** |
| Correct, the other 26 questions | 19 | 20 | 17 |

How far to trust this:

- The gain comes from calculation questions; on the others the agent is slightly worse, mostly by saying "not found" where the baseline answered.
- Against the 8-page baseline, 12 questions became correct and 5 stopped being correct. With so few questions that difference is suggestive, not proven (sign test, p ≈ 0.14).
- On review of the 19 questions that changed, 2 of the agent's new "correct" grades look too lenient and 1 "incorrect" too strict, so the agent's real count is about 55.
- The agent was developed on about 20 of these questions, and the page limits were chosen on all 81, so expect a smaller gain on new questions.
- The agent reads more pages, and uses about 3–4 Gemini requests per question against 1.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and [Node.js](https://nodejs.org/); runs on CPU. Everything used is free: Gemini on its free tier, and open-source models and tools on your computer.

Once:

```
uv sync
npm --prefix frontend install
copy .env.example .env             # then add GEMINI_API_KEY; GEMINI_MODEL is set
uv run python -m ingest            # download, extract, chunk, index: 1 to 2 hours on a 2-core CPU
```

The ingest step downloads the questions and 84 PDFs (166 MB) and is safe to stop and re-run.

Then one command per service, each in its own terminal:

| Service | Command | Address |
|---|---|---|
| API | `uv run uvicorn api.main:app` | http://127.0.0.1:8000 (docs at `/docs`) |
| Web app | `npm --prefix frontend run dev` | http://localhost:5173 |
| Tracing, optional | `powershell -ExecutionPolicy Bypass -File scripts\phoenix.ps1` | http://localhost:6006 |

The web app asks in baseline or agent mode, shows the answer with clickable citations, and lists every page the model was given. From the command line: `uv run python -m rag.pipeline "What was 3M's FY2018 capital expenditure?"`

## Evaluate and test

```
uv run python -m eval.retrieval    # retrieval scores, no Gemini requests
uv run python -m eval.run          # baseline answers and grades, about 160 Gemini requests
uv run python -m eval.run agent    # the agent, about 290 requests (baseline8: 8 pages)
uv run python -m eval.ragas_scores # Ragas metrics for the baseline, about 270 requests
uv run pytest
npm --prefix frontend test
```

Gemini's free tier allows 500 requests a day for this model; answers are cached, so a stopped run continues where it left off.

## Monitoring and tracing

Every question asked through the API adds a line to `data/logs/requests.jsonl`: time, mode, question, status or error, seconds taken, Gemini requests, cache hits and tokens.

Tracing is optional and off by default:

- `LANGSMITH_TRACING=true` in `.env` sends traces to LangSmith (free account and key needed). If LangSmith is not reachable, traces go to Phoenix instead, when it is running.
- `PHOENIX_TRACING=true` sends them only to Phoenix, which runs on this computer, so nothing leaves it. Start it with `scripts\phoenix.ps1` (see above); its data goes to `E:\cache\phoenix`.

Both modes are traced step by step (search, each LLM call, and each agent step), and `eval.run` stores each graded question as a trace.

## Data credit

Evaluated on [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) by Patronus AI (Islam et al., 2023, [arXiv:2311.11944](https://arxiv.org/abs/2311.11944)), licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This project uses a subset of the questions.
