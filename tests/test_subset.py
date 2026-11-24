import pytest

from ingest.subset import select_questions

QUESTIONS = [{"company": "3M"}, {"company": "Johnson & Johnson"}, {"company": "AMD"}]


def test_selects_listed_companies_ignoring_spaces():
    selected = select_questions(QUESTIONS, " Johnson & Johnson, 3M,")
    assert [q["company"] for q in selected] == ["3M", "Johnson & Johnson"]


def test_empty_setting_keeps_all():
    assert select_questions(QUESTIONS, "") == QUESTIONS


def test_unknown_company_is_an_error():
    with pytest.raises(ValueError, match="Pepsi"):
        select_questions(QUESTIONS, "3M,Pepsi")
