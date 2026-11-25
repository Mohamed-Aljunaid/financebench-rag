import pytest

from eval.run import (
    is_not_found,
    judge_prompt,
    make_answerer,
    make_row,
    parse_verdict,
    report,
    summarize,
)
from rag.pipeline import NOT_FOUND, Answer

QUESTION = {
    "financebench_id": "id1",
    "question_type": "metrics-generated",
    "question": "Capex {2018}?",
    "answer": "$1577",
    "justification": None,
    "evidence": [
        {"doc_name": "A", "evidence_page_num": 59},
        {"doc_name": "A", "evidence_page_num": 60},
    ],
}


def make_chunk(page, piece=1):
    return {
        "chunk_id": f"A:p{page}:{piece}",
        "doc_name": "A",
        "page": page,
        "text": f"text {page}",
    }


def make_answer(text="It was $1,577", cited=(), retrieved=(60,)):
    return Answer(text, [make_chunk(p) for p in cited], [], [make_chunk(p) for p in retrieved])


@pytest.mark.parametrize(
    "reply, verdict",
    [
        ("CORRECT\nSame figure.", "correct"),
        ("**Incorrect**\nOther year.", "incorrect"),
        ("The answer is CORRECT", "unclear"),
        ("", "unclear"),
    ],
)
def test_parse_verdict(reply, verdict):
    assert parse_verdict(reply) == verdict


def test_not_found_needs_the_phrase_and_no_citations():
    assert is_not_found(make_answer(NOT_FOUND.capitalize() + "."))
    assert not is_not_found(make_answer())
    assert not is_not_found(make_answer(f"2018 was 5, 2017 {NOT_FOUND}", cited=[60]))


def test_judge_prompt_holds_question_reference_and_answer():
    prompt = judge_prompt(QUESTION, make_answer())
    assert "Capex {2018}?" in prompt and "$1577" in prompt and "It was $1,577" in prompt


def test_row_counts_pages_once_and_from_page_one():
    answer = make_answer(cited=[60, 60, 99], retrieved=[60, 99])
    row = make_row(QUESTION, answer, "correct", "")
    assert row["recall"] == 0.5
    assert (row["cited_pages"], row["cited_evidence_pages"]) == (2, 1)


def test_summary_and_report():
    rows = [
        make_row(QUESTION, make_answer(cited=[60, 99]), "correct", ""),
        make_row(QUESTION, make_answer(), "incorrect", ""),
        make_row(QUESTION, make_answer(NOT_FOUND, retrieved=[5]), "not found", ""),
    ]
    summary = summarize(rows)
    assert summary["Correct"] == "1/3 (33%)"
    assert summary["Not found"] == "1/3 (33%)"
    assert summary["Recall of evidence pages"] == "33.3%"
    assert summary["An evidence page read"] == "2/3 (67%)"
    assert summary["Answers citing an evidence page"] == "1/2 (50%)"
    assert summary["Cited pages that are evidence pages"] == "1/2 (50%)"
    assert summary["Answers with no citation"] == "1/2 (50%)"
    assert "| Correct | 1/3 (33%) | 1/3 (33%) |" in report(rows, "agent", "gemini:x")
    assert summary["Pages read per question"] == "1.0"


def test_summary_of_only_declined_answers():
    rows = [make_row(QUESTION, make_answer(NOT_FOUND), "not found", "")]
    assert summarize(rows)["Answers citing an evidence page"] == "0/0"


class FakeRetriever:
    fiscal_years = {"3M": {2018}}

    def __init__(self):
        self.pages_asked = []

    def search(self, question, k=5, wanted=None):
        self.pages_asked.append(k)
        return [
            make_chunk(60) | {"company": "3M", "fiscal_year": 2018, "doc_type": "10k"},
        ]


class FakeLLM:
    def generate(self, prompt):
        return "Yes [A:p60:1]."


@pytest.mark.parametrize("mode, pages", [("baseline", 5), ("baseline8", 8), ("agent", 8)])
def test_every_mode_answers_with_its_number_of_pages(mode, pages):
    retriever = FakeRetriever()
    answer = make_answerer(mode, retriever, FakeLLM())("q")
    assert answer.text == "Yes [3M 2018 10K, p. 60]."
    assert retriever.pages_asked == [pages]
