"""Select the questions about the companies in the COMPANIES setting.

Run with: uv run python -m ingest.subset
"""

from collections import Counter

from config import settings
from ingest.download import document_names, load_questions


def select_questions(questions: list[dict], companies: str) -> list[dict]:
    """Keep questions about the comma-separated companies; an empty string keeps all."""
    wanted = {name.strip() for name in companies.split(",") if name.strip()}
    unknown = wanted - {q["company"] for q in questions}
    if unknown:
        raise ValueError(f"unknown companies in COMPANIES: {sorted(unknown)}")
    return [q for q in questions if not wanted or q["company"] in wanted]


def load_subset() -> list[dict]:
    """Load the downloaded questions for the configured companies."""
    questions = load_questions(settings.data_dir / "questions.jsonl")
    return select_questions(questions, settings.companies)


if __name__ == "__main__":
    subset = load_subset()
    for company, count in Counter(q["company"] for q in subset).most_common():
        print(f"{company}: {count}")
    print(f"{len(subset)} questions, {len(document_names(subset))} documents")
