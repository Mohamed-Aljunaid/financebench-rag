"""Split the extracted pages into chunks small enough for the embedding model.

A page that fits is one chunk; a longer one is cut into even pieces, at line breaks
where possible. Run with: uv run python -m ingest.chunk
"""

import json
import math
from collections import Counter
from collections.abc import Callable

from tokenizers import Tokenizer

from config import settings
from ingest.subset import load_subset

# bge-small reads 512 tokens, 2 of them special; body + overlap stays safely below that.
BODY_TOKENS = 450
OVERLAP_TOKENS = 50

# Maps a text to the (start, end) character span of each token.
TokenSpans = Callable[[str], list[tuple[int, int]]]


def clean(text: str) -> str:
    """Collapse runs of spaces and drop empty lines."""
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def split_page(text: str, token_spans: TokenSpans, limit: int) -> list[str]:
    """Split text into even pieces of at most limit tokens, never inside a word if avoidable."""
    spans = token_spans(text)

    def cut_point(start: int) -> int:
        remaining = len(spans) - start
        if remaining <= limit:
            return len(spans)
        size = math.ceil(remaining / math.ceil(remaining / limit))
        target = start + size
        gaps = {
            i: text[spans[i - 1][1] : spans[i][0]]
            for i in range(start + max(1, size // 2), start + limit + 1)
        }
        lines = [i for i, gap in gaps.items() if "\n" in gap]
        words = [i for i, gap in gaps.items() if gap]
        return min(lines or words or [target], key=lambda i: abs(i - target))

    pieces, start = [], 0
    while start < len(spans):
        end = cut_point(start)
        pieces.append(text[spans[start][0] : spans[end - 1][1]])
        start = end
    return pieces


def tail(text: str, token_spans: TokenSpans, limit: int) -> str:
    """Return at most the last limit tokens of text, starting at a word."""
    spans = token_spans(text)
    for i in range(max(0, len(spans) - limit), len(spans)):
        if i == 0 or spans[i - 1][1] < spans[i][0]:
            return text[spans[i][0] :]
    return ""


def chunk_document(document: dict, question: dict, token_spans: TokenSpans) -> list[dict]:
    """Chunk one extracted document; question is any FinanceBench row about it."""
    chunks, previous = [], ""
    for page in document["pages"]:
        pieces = split_page(clean(page["text"]), token_spans, BODY_TOKENS)
        for number, piece in enumerate(pieces, 1):
            chunks.append(
                {
                    "chunk_id": f"{document['doc_name']}:p{page['page']}:{number}",
                    "company": question["company"],
                    "fiscal_year": question["doc_period"],
                    "doc_type": question["doc_type"],
                    "doc_name": document["doc_name"],
                    "page": page["page"],
                    # Kept apart from text: it may come from the previous page.
                    "overlap": tail(previous, token_spans, OVERLAP_TOKENS),
                    "text": piece,
                }
            )
            previous = piece
    return chunks


def model_token_spans() -> TokenSpans:
    """Load the embedding model's tokenizer (downloaded once into HF_HOME)."""
    tokenizer = Tokenizer.from_pretrained(settings.embedding_model)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: tokenizer.encode(text, add_special_tokens=False).offsets


def main() -> None:
    """Chunk every document in the subset into data/chunks.jsonl."""
    token_spans = model_token_spans()
    questions = {q["doc_name"]: q for q in load_subset()}
    counts: Counter[str] = Counter()
    with (settings.data_dir / "chunks.jsonl").open("w", encoding="utf-8") as out:
        for name in sorted(questions):
            path = settings.data_dir / "text" / f"{name}.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            for chunk in chunk_document(document, questions[name], token_spans):
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                counts[name] += 1
            print(f"{name}: {len(document['pages'])} pages, {counts[name]} chunks", flush=True)
    print(f"{counts.total()} chunks from {len(counts)} documents")


if __name__ == "__main__":
    main()
