"""The HTTP API: ask a question, check the service, list the documents.

Run with: uv run uvicorn api.main:app
"""

import json
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import settings
from eval.run import make_answerer
from llm.base import LLMError
from rag.citations import readable

log = logging.getLogger("uvicorn.error")  # printed by uvicorn
STAT_KEYS = ("requests", "cache_hits", "input_tokens", "output_tokens", "failures")

# The Vite development server of the frontend.
FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


class Question(BaseModel):
    """What the client asks."""

    question: str = Field(min_length=1, max_length=1000)
    mode: Literal["baseline", "agent"] = "baseline"


def load_services() -> tuple:
    """Load the LLM first, so a missing key fails before the slow model load."""
    from tracing import enable_tracing

    if enable_tracing():
        log.info("LangSmith tracing is on")
    from llm.client import load_llm
    from retrieval.search import load_retriever

    llm = load_llm()
    return load_retriever(), llm


def describe(chunk: dict) -> dict:
    """Return a chunk's ID, metadata, readable label and text, without the overlap."""
    keys = ("chunk_id", "company", "fiscal_year", "doc_type", "doc_name", "page", "text")
    return {k: chunk[k] for k in keys} | {"label": readable(chunk)}


def create_app(
    load: Callable[[], tuple] = load_services,
    log_path: Path = settings.data_dir / "logs" / "requests.jsonl",
) -> FastAPI:
    """Build the app. load returns the retriever and the LLM; each question is logged."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        retriever, llm = load()
        app.state.retriever = retriever
        app.state.llm = llm
        app.state.answerers = {
            mode: make_answerer(mode, retriever, llm) for mode in ("baseline", "agent")
        }
        yield

    app = FastAPI(title="FinanceBench RAG Assistant", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=FRONTEND_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    # shortcut: one question at a time, as the LLM's rate limit is not thread-safe;
    # fine for one local user, make LLM thread-safe before serving several people
    lock = threading.Lock()

    @app.get("/health")
    def health() -> dict:
        """Tell whether the service is up."""
        return {"status": "ok"}

    @app.get("/documents")
    def documents() -> list[dict]:
        """List the indexed documents and how many pages of each have text."""
        found: dict[str, dict] = {}
        for chunk in app.state.retriever.chunks:
            doc = found.setdefault(
                chunk["doc_name"],
                {k: chunk[k] for k in ("doc_name", "company", "fiscal_year", "doc_type")}
                | {"pages": set()},
            )
            doc["pages"].add(chunk["page"])
        return [doc | {"pages": len(doc["pages"])} for _, doc in sorted(found.items())]

    @app.post("/ask")
    def ask(body: Question) -> dict:
        """Answer a question in baseline or agent mode, with verified citations."""
        with lock:
            stats = app.state.llm.stats
            before, started = Counter(stats), time.perf_counter()
            entry = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "mode": body.mode}
            entry["question"] = body.question
            try:
                answer = app.state.answerers[body.mode](body.question)
                entry |= {"status": 200, "citations": len(answer.citations)}
            except LLMError as error:
                entry |= {"status": 503, "error": str(error)[:500]}
                raise HTTPException(503, f"The language model is not available: {error}")
            except Exception as error:
                entry |= {"status": 500, "error": f"{type(error).__name__}: {error}"[:500]}
                raise
            finally:
                entry["seconds"] = round(time.perf_counter() - started, 2)
                entry |= {key: stats[key] - before[key] for key in STAT_KEYS}
                write_log(log_path, entry)
        return {
            "answer": answer.text,
            "mode": body.mode,
            "citations": [describe(c) for c in answer.citations],
            "dropped": answer.dropped,
            "chunks": [describe(c) for c in answer.chunks],
        }

    return app


def write_log(path: Path, entry: dict) -> None:
    """Append one request to the log file and show a short line in the console."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    log.info(
        "%s %s in %.1fs, %d requests, %d cached, %d+%d tokens",
        entry["mode"],
        entry["status"],
        entry["seconds"],
        entry["requests"],
        entry["cache_hits"],
        entry["input_tokens"],
        entry["output_tokens"],
    )


app = create_app()
