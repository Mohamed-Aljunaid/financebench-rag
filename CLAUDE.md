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
- [ ] Phase 6 – LangGraph agent (6.1–6.6 done; 6.4 showed no recall gain on a 12-question sample; single lookups use 8 pages, so 6.7 must also run the baseline at 8; 6.7 started: Gemini daily limit of 500 requests reached at agent question 26 of 81, resume with `uv run python -m eval.run agent`, then `uv run python -m eval.run baseline8`)
- [ ] Phase 7 – API and frontend (started early at the user's request while 6.7 runs; 7.1 API done and tested with fakes, not yet run as a real server; next: step 7.2, frontend setup)
