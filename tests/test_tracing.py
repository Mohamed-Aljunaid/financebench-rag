import os

import pytest
from pydantic import SecretStr

import tracing
from eval.run import evaluate_one, trace_summary
from rag.pipeline import NOT_FOUND, Answer

ENV = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_MODE",
    "LANGSMITH_API_KEY",
    "LANGSMITH_ENDPOINT",
    "LANGSMITH_PROJECT",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "OTEL_SERVICE_NAME",
)
LANGSMITH = "https://smith.test"
PHOENIX = "http://localhost:6006"


@pytest.fixture
def setting(monkeypatch):
    """Change the settings and which services answer; undo environment changes afterwards."""
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    up = set()
    monkeypatch.setattr(tracing, "is_reachable", lambda url, timeout=3: url.split("/info")[0] in up)

    def change(reachable=(), **values):
        up.update(reachable)
        values = {
            "langsmith_tracing": False,
            "phoenix_tracing": False,
            "langsmith_api_key": SecretStr("key"),
            "langsmith_project": "p",
            "langsmith_endpoint": LANGSMITH,
            "phoenix_url": PHOENIX,
        } | values
        for name, value in values.items():
            monkeypatch.setattr(tracing.settings, name, value)

    yield change
    for name in ENV:
        os.environ.pop(name, None)


def environment():
    return {name: os.environ[name] for name in ENV if name in os.environ}


def test_off_by_default(setting):
    setting(reachable=[LANGSMITH, PHOENIX])
    assert tracing.enable_tracing() == "off"
    assert environment() == {}


def test_langsmith_when_reachable(setting):
    setting(reachable=[LANGSMITH, PHOENIX], langsmith_tracing=True)
    assert tracing.enable_tracing("p-eval") == "langsmith"
    assert environment() == {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_TRACING_MODE": "langsmith",
        "LANGSMITH_API_KEY": "key",
        "LANGSMITH_ENDPOINT": LANGSMITH,
        "LANGSMITH_PROJECT": "p-eval",
    }


def test_phoenix_when_langsmith_is_unreachable_and_the_key_stays_home(setting, caplog):
    setting(reachable=[PHOENIX], langsmith_tracing=True)
    assert tracing.enable_tracing() == "phoenix"
    assert "LangSmith is not reachable" in caplog.text
    env = environment()
    assert env["LANGSMITH_TRACING_MODE"] == "otel"
    assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == PHOENIX
    assert "key" not in env.values()  # nor in the headers sent to Phoenix
    assert env["OTEL_EXPORTER_OTLP_HEADERS"] == "x-project=p"


def test_phoenix_only_skips_langsmith(setting):
    setting(reachable=[LANGSMITH, PHOENIX], langsmith_tracing=True, phoenix_tracing=True)
    assert tracing.enable_tracing() == "phoenix"


def test_langsmith_without_a_key_falls_back_to_phoenix(setting, caplog):
    setting(reachable=[LANGSMITH, PHOENIX], langsmith_tracing=True, langsmith_api_key=SecretStr(""))
    assert tracing.enable_tracing() == "phoenix"
    assert "LANGSMITH_API_KEY is empty" in caplog.text


def test_off_when_nothing_is_reachable(setting, caplog):
    setting(langsmith_tracing=True)
    assert tracing.enable_tracing() == "off"
    assert "Phoenix is not running" in caplog.text
    assert environment() == {}


def test_is_reachable_on_a_closed_port():
    assert tracing.is_reachable("http://127.0.0.1:9", timeout=1) is False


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
