import re

from ingest import chunk


def spans(text):
    """Stand-in tokenizer: words and punctuation marks, so no model download."""
    return [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]


QUESTION = {"company": "3M", "doc_period": 2018, "doc_type": "10k"}


def test_clean_keeps_lines_but_drops_blank_ones():
    assert chunk.clean("Net  sales\n \n \n$ \n 5,363 \n") == "Net sales\n$\n5,363"


def test_short_page_is_one_piece_and_blank_page_is_none():
    assert chunk.split_page("a b c", spans, 3) == ["a b c"]
    assert chunk.split_page("", spans, 3) == []


def test_long_page_splits_evenly_at_lines_without_losing_text():
    text = "\n".join(f"line {i} value {i},000" for i in range(40))
    pieces = chunk.split_page(text, spans, 50)
    assert "\n".join(pieces) == text
    sizes = [len(spans(p)) for p in pieces]
    assert max(sizes) <= 50 and min(sizes) >= 25


def test_line_too_long_is_cut_between_words_and_never_inside_a_number():
    pieces = chunk.split_page(" ".join(["5,363"] * 10), spans, 7)
    assert {n for p in pieces for n in p.split()} == {"5,363"}
    assert all(len(spans(p)) <= 7 for p in pieces)


def test_text_with_no_gaps_is_still_cut():
    pieces = chunk.split_page("_," * 10, spans, 7)
    assert "".join(pieces) == "_," * 10
    assert all(len(spans(p)) <= 7 for p in pieces)


def test_tail_starts_at_a_word():
    assert chunk.tail("sales were 5,363", spans, 2) == ""
    assert chunk.tail("sales were 5,363", spans, 4) == "were 5,363"
    assert chunk.tail("short", spans, 4) == "short"


def test_chunk_document_metadata_and_overlap():
    long_page = " ".join(f"w{i}" for i in range(chunk.BODY_TOKENS + 10))
    document = {
        "doc_name": "3M_2018_10K",
        "pages": [
            {"page": 1, "text": "first page"},
            {"page": 2, "text": " \n"},
            {"page": 3, "text": long_page},
        ],
    }
    chunks = chunk.chunk_document(document, QUESTION, spans)
    assert [c["chunk_id"] for c in chunks] == [
        "3M_2018_10K:p1:1",
        "3M_2018_10K:p3:1",
        "3M_2018_10K:p3:2",
    ]
    assert chunks[0] == {
        "chunk_id": "3M_2018_10K:p1:1",
        "company": "3M",
        "fiscal_year": 2018,
        "doc_type": "10k",
        "doc_name": "3M_2018_10K",
        "page": 1,
        "overlap": "",
        "text": "first page",
    }
    assert chunks[1]["overlap"] == "first page"
    assert chunks[1]["text"].endswith(chunks[2]["overlap"])
    assert len(chunks[2]["overlap"].split()) == chunk.OVERLAP_TOKENS
