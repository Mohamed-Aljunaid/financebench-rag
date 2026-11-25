from rag.citations import verify_citations
from rag.pipeline import NOT_FOUND, answer_question, build_prompt


def make_chunk(page, piece=1, doc_type="10k"):
    return {
        "chunk_id": f"3M_2018_10K:p{page}:{piece}",
        "company": "3M",
        "fiscal_year": 2018,
        "doc_type": doc_type,
        "doc_name": "3M_2018_10K",
        "page": page,
        "overlap": "text of the page before",
        "text": f"text of page {page}",
    }


CHUNKS = [make_chunk(60), make_chunk(60, 2), make_chunk(61, doc_type="Earnings")]


def test_valid_citations_become_readable():
    text, cited, dropped = verify_citations("Capex was $1,577 [3M_2018_10K:p60:1].", CHUNKS)
    assert text == "Capex was $1,577 [3M 2018 10K, p. 60]."
    assert cited == [CHUNKS[0]]
    assert dropped == []


def test_several_ids_and_one_label_per_page():
    text, cited, _ = verify_citations(
        "A [3M_2018_10K:p60:1, 3M_2018_10K:p60:2; 3M_2018_10K:p61:1]. B [3M_2018_10K:p60:1].",
        CHUNKS,
    )
    assert text == "A [3M 2018 10K, p. 60; 3M 2018 earnings, p. 61]. B [3M 2018 10K, p. 60]."
    assert cited == CHUNKS


def test_citations_that_were_not_retrieved_are_dropped():
    text, cited, dropped = verify_citations(
        "A [3M_2018_10K:p60:9]. B [3M_2018_10K:p60:1, FAKE:p1:1].", CHUNKS
    )
    assert text == "A. B [3M 2018 10K, p. 60]."
    assert cited == [CHUNKS[0]]
    assert dropped == ["3M_2018_10K:p60:9", "FAKE:p1:1"]


def test_other_brackets_are_left_alone():
    assert verify_citations("It [the company] grew [1].", CHUNKS)[0] == "It [the company] grew [1]."


def test_prompt_labels_chunks_and_leaves_out_the_overlap():
    prompt = build_prompt("Why {x}?", CHUNKS)
    assert "[3M_2018_10K:p60:2] (3M 2018 10K, p. 60)\ntext of page 60" in prompt
    assert "Question: Why {x}?" in prompt
    assert NOT_FOUND in prompt
    assert "page before" not in prompt


def test_notes_come_before_the_question_and_change_nothing_when_empty():
    assert build_prompt("q", CHUNKS, "Note 1") == build_prompt("q", CHUNKS).replace(
        "Question: q", "Note 1\n\nQuestion: q"
    )


def test_answer_question():
    answer = answer_question(
        "q", lambda q: CHUNKS, lambda prompt: "Yes [3M_2018_10K:p61:1] [FAKE:p1:1]."
    )
    assert answer.text == "Yes [3M 2018 earnings, p. 61]."
    assert answer.citations == [CHUNKS[2]]
    assert answer.dropped == ["FAKE:p1:1"]
    assert answer.chunks == CHUNKS


def test_nothing_retrieved_means_not_found_without_asking_the_model():
    assert answer_question("q", lambda q: [], lambda prompt: "made up").text == NOT_FOUND
