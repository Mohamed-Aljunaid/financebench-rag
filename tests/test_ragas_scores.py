import json

import pytest

from eval.ragas_scores import (
    ContextRelevance,
    Faithfulness,
    RagasAdapter,
    SingleTurnSample,
    average,
    report,
    score,
    without_citations,
)
from llm.base import LLMError

SAMPLE = SingleTurnSample(
    user_input="Capex?", response="It was 5. It fell.", retrieved_contexts=["Capex was 5."]
)


class FakeLLM:
    """Return or raise each reply in turn, repeating the last one."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def generate(self, prompt):
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def verdict(statement, value):
    return {"statement": statement, "reason": "r", "verdict": value}


def test_faithfulness_is_the_share_of_supported_statements():
    adapter = RagasAdapter(
        FakeLLM(
            json.dumps({"statements": ["It was 5.", "It fell."]}),
            json.dumps({"statements": [verdict("It was 5.", 1), verdict("It fell.", 0)]}),
        )
    )
    assert score(Faithfulness(llm=adapter), SAMPLE, adapter) == 0.5


def test_context_relevance_is_the_mean_of_two_ratings():
    adapter = RagasAdapter(FakeLLM("2", "1"))
    assert score(ContextRelevance(llm=adapter), SAMPLE, adapter) == 0.75


def test_unreadable_replies_give_no_score():
    adapter = RagasAdapter(FakeLLM("no idea"))
    assert score(Faithfulness(llm=adapter), SAMPLE, adapter) is None
    assert score(ContextRelevance(llm=adapter), SAMPLE, adapter) is None


@pytest.mark.parametrize("metric", [Faithfulness, ContextRelevance])
def test_llm_failures_stop_the_run_instead_of_becoming_blank_scores(metric):
    adapter = RagasAdapter(FakeLLM(LLMError("quota")))
    with pytest.raises(LLMError, match="quota"):
        score(metric(llm=adapter), SAMPLE, adapter)


def test_without_citations():
    text = "It was 5 [3M 2018 10K, p. 60; 3M 2018 earnings, p. 1]. It [the firm] fell."
    assert without_citations(text) == "It was 5. It [the firm] fell."


def test_report_leaves_declined_answers_out_of_faithfulness():
    rows = [
        {"verdict": "correct", "faithfulness": 1.0, "context_relevance": 0.5},
        {"verdict": "correct", "faithfulness": None, "context_relevance": None},
        {"verdict": "not found", "faithfulness": None, "context_relevance": 0.0},
    ]
    table = report(rows, "gemini:x")
    assert "| 1.00 (1/2 scored) |" in table
    assert "| 0.25 (2/3 scored) |" in table
    assert average([]) == "-"
