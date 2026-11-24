"""Download the FinanceBench questions and the PDFs they refer to.

Run with: uv run python -m ingest.download
"""

import json
import re
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

from config import settings

# Pinned revisions, so evaluation scores stay comparable between runs.
QUESTIONS_URL = (
    "https://huggingface.co/datasets/PatronusAI/financebench/resolve/"
    "e04404e3a97f69f79c14d42f24981a1c9c3bcd18/financebench_merged.jsonl"
)
PDF_URL = (
    "https://raw.githubusercontent.com/patronus-ai/financebench/"
    "cc39aeb4afdf33909ee1412188bf89035950c2eb/pdfs/{}.pdf"
)


def fetch(url: str, dest: Path, magic: bytes, attempts: int = 5) -> bool:
    """Download url to dest unless it exists. Return True if it was downloaded."""
    if dest.exists():
        return False
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                # A full read() raises IncompleteRead if the connection drops early.
                body = response.read()
            if not body.startswith(magic):
                raise OSError(f"unexpected content from {url}")
            break
        except (OSError, HTTPException):
            if attempt == attempts:
                raise
            time.sleep(2**attempt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(body)
    part.replace(dest)  # an interrupted run never leaves a half-written dest
    return True


def load_questions(path: Path) -> list[dict]:
    """Read the questions file (one JSON object per line)."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def document_names(questions: list[dict]) -> list[str]:
    """Return the sorted unique document names, rejecting any unsafe as a file name."""
    names = sorted({q["doc_name"] for q in questions})
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"unsafe document name: {name!r}")
    return names


def main() -> None:
    """Download everything that is not already in the data folder."""
    questions_path = settings.data_dir / "questions.jsonl"
    fetch(QUESTIONS_URL, questions_path, b"{")
    questions = load_questions(questions_path)
    names = document_names(questions)
    print(f"{len(questions)} questions, {len(names)} documents")
    for i, name in enumerate(names, 1):
        new = fetch(PDF_URL.format(name), settings.data_dir / "pdfs" / f"{name}.pdf", b"%PDF")
        print(f"[{i}/{len(names)}] {name}: {'downloaded' if new else 'already there'}", flush=True)


if __name__ == "__main__":
    main()
