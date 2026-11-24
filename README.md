# FinanceBench RAG Assistant

Ask questions about US company annual reports (10-K filings) and get answers with verified citations to the company, year and page. Evaluated on the FinanceBench benchmark.

> Work in progress. See `PLAN.md` for the build plan.

## Status

Phase 1 – Setup: uv project (Python 3.12), folder skeleton, Git and the GitHub repository are in place.

## Results

Scores will be added here after the evaluation phase.

## Run locally

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python -c "print('ok')"
```

More instructions will be added as the project is built.

## Data credit

Evaluated on [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) by Patronus AI (Islam et al., 2023, [arXiv:2311.11944](https://arxiv.org/abs/2311.11944)), licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This project uses a subset of the questions.
