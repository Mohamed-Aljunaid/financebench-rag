import json

import pytest

from agent.analysis import Analysis, build_prompt, parse_analysis
from agent.graph import build_graph
from rag.pipeline import NOT_FOUND, answer_question


def make_chunk(page):
    return {
        "chunk_id": f"3M_2018_10K:p{page}:1",
        "company": "3M",
        "fiscal_year": 2018,
        "doc_type": "10k",
        "doc_name": "3M_2018_10K",
        "page": page,
        "text": f"text of page {page}",
    }


CHUNKS = [make_chunk(60), make_chunk(61)]
COMPANIES = {"3M", "Johnson & Johnson"}


def test_graph_falls_back_to_the_baseline_when_the_analysis_is_unreadable():
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return "It was 5 [3M_2018_10K:p60:1] [FAKE:p1:1]."

    baseline = answer_question("Capex?", lambda q: CHUNKS, generate)
    agent = build_graph(lambda q: CHUNKS, generate, COMPANIES).invoke({"question": "Capex?"})
    assert agent["answer"] == baseline
    assert prompts[0] == prompts[2]  # prompts[1] is the analysis


def test_graph_searches_for_every_sub_question_and_drops_repeated_chunks():
    searched = []

    def search(query):
        searched.append(query)
        return CHUNKS + CHUNKS

    reply = json.dumps({"sub_questions": ["3M capex 2018?", "3M revenue 2018?"]})
    state = build_graph(search, lambda prompt: reply, COMPANIES).invoke({"question": "Capex?"})
    assert searched == ["3M capex 2018?", "3M revenue 2018?"]
    assert state["chunks"] == CHUNKS


def test_graph_without_results_says_not_found():
    graph = build_graph(lambda q: [], lambda prompt: "made up", COMPANIES)
    assert graph.invoke({"question": "q"})["answer"].text == NOT_FOUND


def test_analysis_keeps_only_what_is_valid():
    reply = """Here it is:
```json
{"companies": ["johnson & johnson", "Tesla", "3M", "3M"], "years": [2020, "2018", 1066, "x"],
 "needed": "capex / revenue", "sub_questions": ["a?", " b? ", "a?", "", 5]}
```"""
    assert parse_analysis(reply, "q", COMPANIES) == Analysis(
        queries=["a?", "b?"],
        companies=["Johnson & Johnson", "3M"],
        years=[2018, 2020],
        needed="capex / revenue",
    )


def test_analysis_limits_the_sub_questions():
    reply = json.dumps({"sub_questions": [f"{n}?" for n in range(9)]})
    assert parse_analysis(reply, "q", COMPANIES).queries == ["0?", "1?", "2?", "3?"]


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "I cannot do that.",
        "} {",
        '{"sub_questions": ["cut off',
        '{"sub_questions": ["only one?"]}',
        '{"companies": "3M", "years": 2018, "needed": null, "sub_questions": null}',
    ],
)
def test_analysis_falls_back_to_the_question(reply):
    assert parse_analysis(reply, "q", COMPANIES) == Analysis(["q"])


def test_analysis_prompt_lists_the_companies_and_keeps_braces():
    prompt = build_prompt("Why {x}?", COMPANIES)
    assert "3M, Johnson & Johnson" in prompt
    assert "Question: Why {x}?" in prompt
    assert '{"companies": [], "years": []' in prompt
