"""The HTTP API: ask a question, check the service, list the documents.

Run with: uv run uvicorn api.main:app
"""

import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from eval.run import make_answerer
from llm.base import LLMError
from rag.citations import readable

# The Vite development server of the frontend.
FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


class Question(BaseModel):
    """What the client asks."""

    question: str = Field(min_length=1, max_length=1000)
    mode: Literal["baseline", "agent"] = "baseline"


def load_services() -> tuple:
    """Load the LLM first, so a missing key fails before the slow model load."""
    from llm.client import load_llm
    from retrieval.search import load_retriever

    llm = load_llm()
    return load_retriever(), llm


def describe(chunk: dict) -> dict:
    """Return a chunk's ID, metadata, readable label and text, without the overlap."""
    keys = ("chunk_id", "company", "fiscal_year", "doc_type", "doc_name", "page", "text")
    return {k: chunk[k] for k in keys} | {"label": readable(chunk)}


def create_app(load: Callable[[], tuple] = load_services) -> FastAPI:
    """Build the app. load returns the retriever and the LLM."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        retriever, llm = load()
        app.state.retriever = retriever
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
            try:
                answer = app.state.answerers[body.mode](body.question)
            except LLMError as error:
                raise HTTPException(503, f"The language model is not available: {error}")
        return {
            "answer": answer.text,
            "mode": body.mode,
            "citations": [describe(c) for c in answer.citations],
            "dropped": answer.dropped,
            "chunks": [describe(c) for c in answer.chunks],
        }

    return app


app = create_app()
