import json

import pytest

from agent import evidence, lookups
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
YEARS = {"3M": {2018, 2022}, "Johnson & Johnson": {2022}}
COMPANIES = set(YEARS)


def find_chunks(query, k=5, wanted=None):
    return CHUNKS


def test_graph_falls_back_to_the_baseline_when_the_analysis_is_unreadable():
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return "It was 5 [3M_2018_10K:p60:1] [FAKE:p1:1]."

    baseline = answer_question("Capex?", find_chunks, generate)
    agent = build_graph(find_chunks, generate, YEARS).invoke({"question": "Capex?"})
    assert agent["answer"] == baseline
    assert prompts[0] == prompts[3]  # 1 is the analysis, 2 the evidence check


def test_graph_searches_for_every_sub_question_and_drops_repeated_chunks():
    searched = []

    def search(query, k, wanted):
        searched.append((query, k))
        return CHUNKS + CHUNKS

    reply = json.dumps({"sub_questions": ["3M capex 2018?", "3M revenue 2018?"]})
    state = build_graph(search, lambda prompt: reply, YEARS).invoke({"question": "Capex?"})
    assert searched == [("3M capex 2018?", 3), ("3M revenue 2018?", 3)]
    assert state["chunks"] == CHUNKS


def test_graph_searches_eight_pages_for_a_single_lookup():
    searched = []

    def search(query, k, wanted):
        searched.append((query, k, wanted))
        return CHUNKS

    reply = json.dumps({"companies": ["3M"], "years": [2018], "sub_questions": ["reworded?"]})
    build_graph(search, lambda prompt: reply, YEARS).invoke({"question": "Capex?"})
    assert searched == [("Capex?", 8, {"company": {"3M"}, "fiscal_year": {2018}})]


def test_graph_without_results_says_not_found():
    graph = build_graph(lambda *args: [], lambda prompt: "made up", YEARS)
    assert graph.invoke({"question": "q"})["answer"].text == NOT_FOUND


def make_search(searched):
    """Rank pages 1, 2, 3... for any query, and record the calls."""

    def search(query, k, wanted):
        searched.append((query, k, wanted))
        return [make_chunk(page) for page in range(1, k + 1)]

    return search


def make_generate(*checks):
    """Analyse as 3M in 2018, answer each evidence check in turn, then answer "done"."""
    checks = list(checks)

    def generate(prompt):
        if prompt.startswith("You plan"):
            return json.dumps({"companies": ["3M"], "years": [2018]})
        return checks.pop(0) if prompt.startswith("You check") else "done"

    return generate


ENOUGH = json.dumps({"facts": [{"fact": "capex", "id": "3M_2018_10K:p1:1"}], "queries": []})


def missing(query):
    return json.dumps({"facts": [{"fact": "capex", "id": None}], "queries": [query]})


def page_numbers(state):
    return [c["page"] for c in state["chunks"]]


def test_enough_evidence_means_no_retry():
    searched = []
    graph = build_graph(make_search(searched), make_generate(ENOUGH), YEARS)
    state = graph.invoke({"question": "q"})
    assert len(searched) == 1
    assert state["retries"] == 0
    assert state["answer"].text == "done"


def test_retry_uses_the_new_query_and_adds_unseen_pages():
    searched = []
    generate = make_generate(missing("balance sheet"), ENOUGH)
    state = build_graph(make_search(searched), generate, YEARS).invoke({"question": "q"})
    year = {"company": {"3M"}, "fiscal_year": {2018}}
    assert searched == [("q", 8, year), ("balance sheet", 16, year)]
    assert page_numbers(state) == list(range(1, 17))
    assert state["retries"] == 1


def test_at_most_two_retries_and_the_last_one_looks_in_every_year():
    searched = []
    generate = make_generate(missing("a"), missing("b"))  # a third check would fail
    state = build_graph(make_search(searched), generate, YEARS).invoke({"question": "q"})
    assert [(query, wanted) for query, _, wanted in searched[1:]] == [
        ("a", {"company": {"3M"}, "fiscal_year": {2018}}),
        ("b", {"company": {"3M"}}),
    ]
    assert page_numbers(state) == list(range(1, 25))
    assert state["retries"] == 2
    assert state["answer"].text == "done"


@pytest.mark.parametrize("question, count", [("What is the ratio?", 1), ("Who is it?", 0)])
def test_graph_calculates_only_when_it_may_be_needed(question, count):
    plan = {
        "figures": [{"name": "page", "value": 1, "id": "3M_2018_10K:p1:1"}],
        "steps": [{"name": "double", "expression": "page * 2"}],
    }
    other = make_generate(ENOUGH)

    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return json.dumps(plan) if prompt.startswith("You prepare") else other(prompt)

    state = build_graph(make_search([]), generate, YEARS).invoke({"question": question})
    assert [c.value for c in state["calculations"]] == [2] * count
    assert ("- double = page * 2 = 2, from" in prompts[-1]) == bool(count)
    assert state["answer"].text == "done"


def test_run_skips_seen_pages_and_keeps_whole_pages():
    def search(query, k, wanted):
        return [make_chunk(1), make_chunk(2), make_chunk(2) | {"chunk_id": "x:p2:2"}, make_chunk(3)]

    found = lookups.run([("q", None)], search, 1, {("3M_2018_10K", 1)})
    assert [c["chunk_id"] for c in found] == ["3M_2018_10K:p2:1", "x:p2:2"]


def facts(*ids, queries=("a",)):
    return json.dumps({"facts": [{"fact": "f", "id": i} for i in ids], "queries": list(queries)})


@pytest.mark.parametrize(
    "reply, queries",
    [
        (facts("3M_2018_10K:p60:1", "[3M_2018_10K:p61:1]", queries=[]), []),
        (facts("3M_2018_10K:p60:1"), ["a"]),  # it asks for more
        (facts(None, queries=[{"query": "a"}, {"other": 1}]), ["a"]),
        (facts("3M_2018_10K:p60:1", None), ["a"]),
        (facts("3M_2018_10K:p99:1"), ["a"]),  # this chunk was not retrieved
        (facts("null"), ["a"]),
        (facts(5), ["a"]),
        (f"```json\n{facts(None)}\n```", ["a"]),
        (facts(None, queries=[" a ", "a", "", 3, "b", "c"]), ["a", "b"]),
        (facts(None, queries=[]), ["q"]),
        (facts(queries=[]), ["q"]),
        ('{"facts": null, "queries": ["a"]}', []),
        ('{"facts": [], "queries": "a"}', []),
        ("not sure", []),
    ],
)
def test_parse_missing_trusts_only_retrieved_chunks(reply, queries):
    assert evidence.parse_missing(reply, "q", CHUNKS) == queries


def test_evidence_prompt_holds_the_question_and_labelled_excerpts():
    prompt = evidence.build_prompt("Why {x}?", "capex", CHUNKS)
    assert "Question: Why {x}?\nNeeded: capex" in prompt
    assert "[3M_2018_10K:p60:1] (3M 2018 10K, p. 60)" in prompt
    assert "(none)" in evidence.build_prompt("q", "", [])


def test_plan_searches_per_sub_question_company_and_year():
    analysis = Analysis(["a", "b"], ["3M", "Johnson & Johnson"], [2018, 2021, 2022])
    mmm_2018 = {"company": {"3M"}, "fiscal_year": {2018}}
    mmm_2022 = {"company": {"3M"}, "fiscal_year": {2022}}
    jnj_2022 = {"company": {"Johnson & Johnson"}, "fiscal_year": {2022}}
    assert lookups.plan(analysis, YEARS) == [
        ("a", mmm_2018),
        ("a", mmm_2022),
        ("a", jnj_2022),
        ("b", mmm_2018),
        ("b", mmm_2022),
        ("b", jnj_2022),
    ]


def test_plan_without_usable_years_or_companies():
    assert lookups.plan(Analysis(["a"], ["3M"], [2021]), YEARS) == [("a", {"company": {"3M"}})]
    assert lookups.plan(Analysis(["a"], [], [2018]), YEARS) == [("a", None)]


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
