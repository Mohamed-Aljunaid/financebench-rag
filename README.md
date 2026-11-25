# FinanceBench RAG Assistant

Ask questions about US company annual reports (10-K filings) and get answers with verified citations to the company, year and page. Evaluated on the FinanceBench benchmark.

> Work in progress. See `PLAN.md` for the build plan.

## Status

Phases 1 (setup), 2 (data and ingestion), 3 (retrieval) and 4 (generation and citations) are done. The subset is 10 companies: 81 FinanceBench questions over 33 documents (10-K, 10-Q, 8-K and earnings releases), 4,499 pages, 8,616 chunks, embedded locally with `bge-small-en-v1.5` in a Chroma index.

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

The same model wrote and graded the answers. On review, 3 of the 45 "correct" grades look too lenient. Some correct answers cite other pages that also hold the answer. Ragas scores are still to come.

## Run locally

Requires [uv](https://docs.astral.sh/uv/). To ask questions, copy `.env.example` to `.env` and add a Gemini API key.

```
uv sync
uv run python -m ingest.download   # questions and PDFs, 166 MB
uv run python -m ingest.extract    # text, page by page
uv run python -m ingest.chunk
uv run python -m ingest.index      # 1 to 2 hours on a 2-core CPU; safe to stop and re-run
uv run python -m eval.retrieval    # retrieval scores
uv run python -m eval.run          # answers and grades, about 160 Gemini requests
uv run python -m rag.pipeline "What was 3M's FY2018 capital expenditure?"
uv run pytest
```

More instructions will be added as the project is built.

## Data credit

Evaluated on [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) by Patronus AI (Islam et al., 2023, [arXiv:2311.11944](https://arxiv.org/abs/2311.11944)), licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This project uses a subset of the questions.
