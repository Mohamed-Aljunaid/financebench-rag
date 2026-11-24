# FinanceBench RAG Assistant – Project Plan

This document is a build plan meant to be handed to Claude Code. Work through the phases in order. Finish and test each phase before starting the next.

## 1. Project overview

A question-answering assistant over US company annual reports (10-K filings). A user asks a question such as "How did Apple's operating income change from 2022 to 2023?" and the system finds the relevant pages, answers, and cites the company, year and page for every claim.

The project is a portfolio piece. Its key selling points:

- Measured quality: every change is scored against the FinanceBench benchmark.
- A simple RAG baseline first, then a LangGraph agent for multi-step questions, with scores showing the improvement.
- Model-agnostic design: Gemini by default, with Claude and OpenAI as drop-in options.
- Custom citations that are checked in code, not just trusted from the model.

## 2. Environment and constraints (must follow)

- OS: Windows. 8 GB RAM. No GPU. Everything must run on CPU and stay light on memory.
- The C: drive is full. The entire project and ALL caches must live on the E: drive. Project root: `E:\projects\financebench-rag`.
- Set these user environment variables before installing anything (run `E:\projects\setup_e_drive.ps1`):
  - `UV_CACHE_DIR=E:\cache\uv`
  - `UV_PYTHON_INSTALL_DIR=E:\cache\uv-python`
  - `HF_HOME=E:\cache\huggingface`
  - `SENTENCE_TRANSFORMERS_HOME=E:\cache\sentence-transformers`
  - `npm_config_cache=E:\cache\npm`
  - `TEMP` and `TMP` = `E:\cache\temp`
- Never write data, models, indexes or logs to C:. Check every library's default cache path.
- Some services may be blocked (for example Docker Hub or some cloud APIs). Prefer open-source, locally-run tools. Do not rely on any service without a local fallback.
- No paid API keys yet. The default LLM is Gemini (free tier). Expect rate limits: add throttling, retries with backoff, and caching of LLM responses.

## 3. Tech stack

- Python environment and packages: uv
- Backend: FastAPI
- Frontend: React (Vite + TypeScript)
- PDF parsing: PyMuPDF
- Embeddings: local `BAAI/bge-small-en-v1.5` via sentence-transformers, on CPU
- Vector store: Chroma (persistent, stored on E:)
- Keyword search: BM25 via `rank_bm25`
- Agent orchestration: LangGraph (phase 6 only)
- LLM: Gemini via the `google-genai` SDK (default); Anthropic and OpenAI as optional providers
- Evaluation: custom script plus Ragas
- Tracing and monitoring: LangSmith (developer has experience with it), with Arize Phoenix or Langfuse as a local fallback
- Config: `.env` file plus pydantic-settings

## 4. Architecture

- `ingest/` – downloads PDFs, extracts text page by page, chunks, embeds, indexes.
- `retrieval/` – hybrid search (vector + BM25) with metadata filters for company and year.
- `llm/` – a provider interface with a `generate()` method. Implementations: `GeminiProvider` (default), `AnthropicProvider`, `OpenAIProvider`. The provider is chosen with the `LLM_PROVIDER` env var.
- `rag/` – the baseline pipeline: retrieve, build prompt, generate, parse citations.
- `agent/` – the LangGraph agent.
- `eval/` – benchmark runner and reports.
- `api/` – FastAPI app.
- `frontend/` – React app.

## 5. Build phases

### Phase 1 – Setup

- Set the environment variables above. Create the project with `uv init` on E:.
- Set up the folder structure, `.env.example`, `.gitignore`, and a README skeleton.
- Initialise Git, create a GitHub repository, and push the first commit.
- Done when: `uv run python -c "print('ok')"` works, the repo is on GitHub, and nothing was written to C:.

### Phase 2 – Data and ingestion

- **Step 2.1 – Download data:** get the FinanceBench open-source sample (150 questions) from Hugging Face (`PatronusAI/financebench`) and the PDFs from the `patronus-ai/financebench` GitHub repo. Store them under `E:\projects\financebench-rag\data`. Keep PDFs out of Git.
- **Step 2.2 – Pick the subset:** choose about 10 companies and only the questions about them. Make the company list a config setting so it can grow to all 150 questions later.
- **Step 2.3 – Extract text:** extract text page by page with PyMuPDF and save it as JSON per document. Test on 2 or 3 PDFs first.
- **Step 2.4 – Chunk:** baseline = one chunk per page, with a short overlap from the previous page; split very long pages into smaller pieces. Store metadata on every chunk: company, fiscal year, document name, page number, chunk ID. Add unit tests.
- **Step 2.5 – Embed and index:** embed in small batches with `BAAI/bge-small-en-v1.5` to stay within 8 GB RAM. Persist the Chroma index on E:.
- Done when: the index builds without errors and a test query returns sensible pages.

### Phase 3 – Retrieval

- Hybrid search: combine vector and BM25 results (for example with reciprocal rank fusion).
- Metadata filters: extract company and year from the question when possible and filter before searching.
- Done when: for most test questions, the FinanceBench evidence page appears in the top 5 results. Report this as retrieval recall@5.

### Phase 4 – Generation and citations

- Label each retrieved chunk in the prompt with its ID, company, year and page.
- Instruct the model to cite chunk IDs after every factual claim, and to say "not found in the documents" when the answer is not there.
- In code: parse the cited IDs, verify they were among the retrieved chunks, drop invalid ones, and turn valid ones into readable citations (company, year, page).
- Done when: answers come back with valid, verified citations.

### Phase 5 – Evaluation (baseline)

- Script that runs the pipeline on the selected FinanceBench questions and saves results to a file.
- Metrics: answer correctness (using an LLM as judge against the reference answer), retrieval recall@5, and citation accuracy (does the cited page match the FinanceBench evidence page).
- Add Ragas metrics for faithfulness and context relevance.
- Cache LLM calls and throttle requests to respect Gemini free-tier limits.
- Save a results table in `eval/reports/` and put the baseline scores in the README.

### Phase 6 – LangGraph agent

- Purpose: handle multi-step questions (comparisons across years or companies, calculations) where the baseline fails.
- **Step 6.1 – Graph skeleton:** define the LangGraph state and a minimal graph (analyse → retrieve → answer) that reproduces the baseline.
- **Step 6.2 – Question analysis:** a node that extracts companies, years and what is needed, and splits the question into sub-questions.
- **Step 6.3 – Retrieval per sub-question:** retrieve separately for each company and year, reusing the existing retrieval code.
- **Step 6.4 – Evidence check and retry:** a node that checks whether enough evidence was found, and rewrites the query and retries (maximum 2 retries) if not.
- **Step 6.5 – Calculation:** do arithmetic in Python, not in the model, and keep track of which chunks each number came from.
- **Step 6.6 – Final answer:** write the answer with verified citations, reusing the citation code from Phase 4.
- **Step 6.7 – Evaluate:** run the same evaluation and compare with the baseline in the README.

### Phase 7 – API and frontend

- **Step 7.1 – API:** FastAPI endpoints `POST /ask` (question, mode: baseline or agent), `GET /health`, `GET /documents`. Add CORS for the local frontend and basic tests.
- **Step 7.2 – Frontend setup:** create the React app with Vite + TypeScript in `frontend/`, with the npm cache on E:.
- **Step 7.3 – Ask screen:** question box, loading state, and the answer.
- **Step 7.4 – Citations panel:** clickable citations showing company, year and page, plus a panel showing the retrieved chunks.
- **Step 7.5 – Mode toggle:** switch between baseline and agent.
- Done when: the full flow works locally in the browser.

### Phase 8 – Tracing and monitoring

- Use LangSmith for tracing LangGraph runs and storing evaluation results.
- Make tracing optional via an env var, with Phoenix or Langfuse as a local fallback in case LangSmith is unreachable.
- Log latency, token usage and errors per request.

### Phase 9 – Packaging and deployment (optional, last)

- First goal: everything runs locally with one command per service, documented in the README.
- Record a short demo video and add screenshots and the score tables to the README.
- Optional: containerise with Podman or Docker Engine if base images can be pulled.
- Optional: try free hosting such as Hugging Face Spaces. Check availability first.

## 6. Rules for Claude Code

- Follow the phases in order. Do not start a new phase until the current one is tested.
- Work on one step at a time. After every step: run the tests, commit with a clear message (for example `phase-2.3: extract text from PDFs`), and push to GitHub.
- At the end of each phase, also tag the commit (for example `phase-2-done`) and push the tag.
- If a step fails or is unclear, stop and ask instead of guessing.
- Keep everything on E:. Never write caches, models or data to C:.
- Keep memory use low: batch processing, small models, no loading of all PDFs into memory at once.
- Keep the LLM provider swappable. No provider-specific code outside `llm/`.
- Never commit API keys, `.env`, PDFs, indexes or model files. Keep them in `.gitignore`.
- Write simple, readable code with short docstrings. Add basic tests for chunking, retrieval and citation parsing.
- After each phase, update the README with what was built and any scores.
