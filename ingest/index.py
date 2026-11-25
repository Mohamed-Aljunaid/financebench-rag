"""Embed the chunks and store them in a Chroma index on disk.

Safe to stop and re-run: chunks already stored unchanged are skipped.
Run with: uv run python -m ingest.index
"""

from collections.abc import Callable
from itertools import batched
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from config import settings
from ingest.download import load_jsonl


def open_collection(path: Path) -> chromadb.Collection:
    """Open the index, with one collection per embedding model so vectors never mix."""
    client = chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )
    return client.get_or_create_collection(
        settings.embedding_model.split("/")[-1],
        # We pass our own vectors; Chroma's default would download a model to C:.
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )


def to_record(chunk: dict) -> tuple[str, dict]:
    """Split a chunk into the document text and the metadata that Chroma stores."""
    return chunk["text"], {k: v for k, v in chunk.items() if k not in ("chunk_id", "text")}


def index_chunks(
    collection: chromadb.Collection,
    chunks: list[dict],
    embed: Callable[[list[str]], list],
    batch_size: int,
) -> int:
    """Make the collection match chunks. Return how many had to be embedded."""
    stored = collection.get(include=["documents", "metadatas"])
    records = dict(zip(stored["ids"], zip(stored["documents"], stored["metadatas"])))
    for stale in batched(records.keys() - {c["chunk_id"] for c in chunks}, 1000):
        collection.delete(ids=list(stale))
    todo = [c for c in chunks if records.get(c["chunk_id"]) != to_record(c)]
    todo.sort(key=lambda c: len(c["text"]))  # similar lengths per batch means less padding
    done = 0
    for batch in batched(todo, batch_size):
        documents, metadatas = zip(*map(to_record, batch))
        collection.upsert(
            ids=[c["chunk_id"] for c in batch],
            documents=list(documents),
            metadatas=list(metadatas),
            embeddings=embed([f"{c['overlap']}\n{c['text']}" for c in batch]),
        )
        done += len(batch)
        if done // 500 > (done - len(batch)) // 500:
            print(f"{done}/{len(todo)} embedded", flush=True)
    return done


def main() -> None:
    """Index data/chunks.jsonl."""
    chunks = load_jsonl(settings.data_dir / "chunks.jsonl")
    collection = open_collection(settings.chroma_dir)
    model = SentenceTransformer(settings.embedding_model, device="cpu")

    def embed(texts: list[str]) -> list:
        return model.encode(texts, batch_size=len(texts), normalize_embeddings=True)

    done = index_chunks(collection, chunks, embed, settings.embedding_batch_size)
    print(f"{done} embedded, {collection.count()} chunks in the index")


if __name__ == "__main__":
    main()
