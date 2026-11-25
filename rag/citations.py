"""Check the chunk IDs a model cites and turn them into readable citations."""

import re

# Text in square brackets that holds at least one chunk ID, such as [3M_2018_10K:p60:1].
CITATION = re.compile(r"\s*\[([^\[\]]*[\w-]+:p\d+:\d+[^\[\]]*)\]")
CHUNK_ID = re.compile(r"[\w-]+:p\d+:\d+")


def readable(chunk: dict) -> str:
    """Return a citation such as "3M 2018 10K, p. 60"."""
    doc_type = chunk["doc_type"]
    label = doc_type.lower() if doc_type == "Earnings" else doc_type.upper()
    return f"{chunk['company']} {chunk['fiscal_year']} {label}, p. {chunk['page']}"


def verify_citations(text: str, chunks: list[dict]) -> tuple[str, list[dict], list[str]]:
    """Replace valid chunk IDs by readable citations and drop the invalid ones.

    Only the retrieved chunks are valid. Return the new text, the cited chunks in order of
    first use, and the dropped IDs.
    """
    by_id = {c["chunk_id"]: c for c in chunks}
    cited: dict[str, dict] = {}
    dropped: dict[str, None] = {}

    def replace(match: re.Match) -> str:
        ids = CHUNK_ID.findall(match[1])
        valid = [i for i in ids if i in by_id]
        dropped.update(dict.fromkeys(i for i in ids if i not in by_id))
        cited.update({i: by_id[i] for i in valid})
        # Chunks of one page read the same, so name the page once.
        labels = dict.fromkeys(readable(by_id[i]) for i in valid)
        return f" [{'; '.join(labels)}]" if labels else ""

    return CITATION.sub(replace, text).strip(), list(cited.values()), list(dropped)
