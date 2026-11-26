# FinanceBench RAG Assistant – instructions for Claude Code

The full plan is in `PLAN.md`. Read it before doing anything.

## How to work

- Do one step at a time, in the order of PLAN.md. Do only the step or phase the user asks for.
- After every step: run the tests, commit with a clear message (for example `phase-2.3: short description`), and push to GitHub.
- At the end of each phase, tag the commit (for example `phase-2-done`) and push the tag.
- If a step fails or is unclear, stop and ask. Do not guess.
- After each phase, update the Progress section below and the README.

## Machine constraints (must follow)

- Windows, 8 GB RAM, no GPU. Keep memory use low and run everything on CPU.
- The C: drive is full. Everything stays in this folder on E:, and all caches go to `E:\cache` (see `E:\projects\setup_e_drive.ps1`). Check each library's default cache path.
- Some online services may be blocked. Prefer open-source, local tools with a local fallback.
- Default LLM is Gemini on the free tier: throttle, retry with backoff, and cache responses.

## Code rules

- Use uv for everything: `uv add <package>`, `uv run <command>`. No pip, no global installs.
- Backend: FastAPI. Frontend: React with Vite + TypeScript in `frontend/`.
- Keep the LLM provider swappable. No provider-specific code outside `llm/`.
- Never commit API keys, `.env`, datasets, models, indexes or databases.
- Simple, readable code with short docstrings and tests in `tests/`.
- Raw PDFs, extracted text and the Chroma index live in `data/` (ignored by Git).

## Progress

- [x] Phase 1 – Setup
- [x] Phase 2 – Data and ingestion
- [x] Phase 3 – Retrieval
- [x] Phase 4 – Generation and citations
- [ ] Phase 5 – Evaluation (core scores done; Ragas left for later by the user: `uv run python -m eval.ragas_scores` stopped at 3 of 81 on Gemini 503 errors; then add Ragas scores to the README and tag)
- [x] Phase 6 – LangGraph agent (agent 56/81 correct, baseline 45 at 5 pages and 49 at 8; not tagged yet, waiting for the user because Phase 5 is still open)
- [x] Phase 7 – API and frontend (the user ran the full flow in a browser; agent mode in the browser not yet seen)
- [ ] Phase 8 – Tracing and monitoring (built; 8.1 done: per-request log in data/logs/requests.jsonl; 8.2 LangSmith tracing written and tested with tracing off; real trace postponed by the user: a LANGSMITH_API_KEY exists at Windows user level, so ask which key to use before switching tracing on; 8.3 done: Phoenix fallback tested for real with both modes; Phase 8 not tagged until a real LangSmith trace is checked)
- [ ] Phase 9 – Packaging (optional; 9.1 done: one command per service, quick start checked on a fresh clone; next: ask the user about screenshots, demo video, containers or hosting)
