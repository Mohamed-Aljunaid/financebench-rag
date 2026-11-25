import pytest

from retrieval.expand import expand


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What is the FY2018 capex?", "purchases of property plant and equipment"),
        ("What is net AR?", "trade receivables"),
        ("Year end FY2018 net PPNE?", "property plant and equipment net"),
        ("What is the quick ratio?", "total current liabilities"),
    ],
)
def test_expand_keeps_the_question_and_adds_filing_terms(question, expected):
    expanded = expand(question)
    assert expanded.startswith(question + " ")
    assert expected in expanded


def test_expand_leaves_other_questions_unchanged():
    assert expand("Are there parts of an argument?") == "Are there parts of an argument?"
