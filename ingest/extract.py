"""Extract text page by page from the subset's PDFs into one JSON file per document.

Run with: uv run python -m ingest.extract [doc_name ...]   (default: the whole subset)
"""

import json
import sys
from pathlib import Path

import pymupdf

from config import settings
from ingest.download import document_names
from ingest.subset import load_subset


def extract_pages(pdf_path: Path) -> list[dict]:
    """Return the text of every page, including blank ones.

    Pages count from 1, as in a PDF viewer; FinanceBench's evidence_page_num counts from 0.
    """
    with pymupdf.open(pdf_path) as pdf:
        return [{"page": i, "text": page.get_text()} for i, page in enumerate(pdf, 1)]


def main() -> None:
    """Extract the named documents, or every document in the subset."""
    available = document_names(load_subset())
    names = sys.argv[1:] or available
    unknown = set(names) - set(available)
    if unknown:
        sys.exit(f"not in the subset: {sorted(unknown)}")
    out_dir = settings.data_dir / "text"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        pages = extract_pages(settings.data_dir / "pdfs" / f"{name}.pdf")
        document = {"doc_name": name, "pages": pages}
        (out_dir / f"{name}.json").write_text(
            json.dumps(document, ensure_ascii=False), encoding="utf-8"
        )
        blank = [p["page"] for p in pages if not p["text"].strip()]
        print(f"{name}: {len(pages)} pages" + (f", no text on {blank}" if blank else ""))


if __name__ == "__main__":
    main()
