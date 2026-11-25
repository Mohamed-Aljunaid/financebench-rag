"""Measure retrieval on the subset's questions.

Run with: uv run python -m eval.retrieval
"""

from collections.abc import Iterable

from ingest.subset import load_subset
from retrieval.search import load_retriever

Page = tuple[str, int]


def evidence_pages(question: dict) -> set[Page]:
    """Return the evidence pages, counted from 1 (FinanceBench counts from 0)."""
    return {(e["doc_name"], e["evidence_page_num"] + 1) for e in question["evidence"]}


def recall(found: Iterable[Page], evidence: set[Page]) -> float:
    """Return the share of the evidence pages that were found."""
    return len(set(found) & evidence) / len(evidence)


def main() -> None:
    """Print recall and hit rate at 5 and 10 pages."""
    questions = load_subset()
    retriever = load_retriever()
    for k in (5, 10):
        scores = [
            recall(
                [(c["doc_name"], c["page"]) for c in retriever.search(q["question"], k)],
                evidence_pages(q),
            )
            for q in questions
        ]
        hits, total = sum(s > 0 for s in scores), len(scores)
        print(
            f"top {k} pages: recall {sum(scores) / total:.1%}, "
            f"at least one evidence page {hits}/{total} ({hits / total:.0%})"
        )


if __name__ == "__main__":
    main()
