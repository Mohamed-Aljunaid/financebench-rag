import os

import pytest
from pydantic import SecretStr

import tracing
from eval.run import evaluate_one, trace_summary
from rag.pipeline import NOT_FOUND, Answer

ENV = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT")


@pytest.fixture
def setting(monkeypatch):
    """Change the settings and undo any environment change afterwards."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)

    def change(**values):
        for name, value in values.items():
            monkeypatch.setattr(tracing.settings, name, value)

    yield change
    for name in ENV:
        os.environ.pop(name, None)


def test_off_by_default(setting):
    setting(langsmith_tracing=False, langsmith_api_key=SecretStr("key"))
    assert tracing.enable_tracing() is False
    assert "LANGSMITH_TRACING" not in os.environ


def test_stays_off_without_a_key(setting, caplog):
    setting(langsmith_tracing=True, langsmith_api_key=SecretStr(""))
    assert tracing.enable_tracing() is False
    assert "LANGSMITH_API_KEY is empty" in caplog.text
    assert "LANGSMITH_TRACING" not in os.environ


def test_on_copies_the_settings_to_the_environment(setting):
    setting(langsmith_tracing=True, langsmith_api_key=SecretStr("key"), langsmith_project="p")
    assert tracing.enable_tracing() is True
    assert [os.environ[name] for name in ENV] == ["true", "key", "p"]
    tracing.enable_tracing("p-eval")
    assert os.environ["LANGSMITH_PROJECT"] == "p-eval"


QUESTION = {"question": "Capex?", "answer": "$5", "justification": None}


def test_evaluate_one_grades_an_answer():
    answer = Answer("It was $5 [x]", [{"chunk_id": "x"}], [], [])
    result = evaluate_one(QUESTION, lambda q: answer, lambda prompt: "CORRECT\nSame figure.")
    assert result == (answer, "correct", "CORRECT\nSame figure.")
    assert trace_summary(result) == {
        "answer": "It was $5 [x]",
        "verdict": "correct",
        "reason": "CORRECT\nSame figure.",
    }


def test_evaluate_one_does_not_grade_a_declined_answer():
    graded = []
    answer = Answer(NOT_FOUND, [], [], [])
    result = evaluate_one(QUESTION, lambda q: answer, graded.append)
    assert result == (answer, "not found", "")
    assert graded == []
