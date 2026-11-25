import json

import pytest

from agent.calculate import (
    Figure,
    build_prompt,
    calculate,
    evaluate,
    format_notes,
    is_needed,
    is_printed,
)


def make_chunk(page, text):
    return {
        "chunk_id": f"A:p{page}:1",
        "company": "3M",
        "fiscal_year": 2018,
        "doc_type": "10k",
        "page": page,
        "text": text,
    }


CHUNKS = [make_chunk(1, "Net sales\n$\n32,765\n(1,577)"), make_chunk(2, "Net income 5,349.5")]
SALES = {"name": "sales", "value": 32765, "id": "A:p1:1"}
INCOME = {"name": "income", "value": 5349.5, "id": "[A:p2:1]"}


def reply(figures, *steps):
    plan = {"figures": figures, "steps": [{"name": n, "expression": e} for n, e in steps]}
    return f"```json\n{json.dumps(plan)}\n```"


@pytest.mark.parametrize(
    "expression, value",
    [
        ("(a + b) / 2", 3),
        ("-a * 3 - b", -10),
        ("max(a, b) - abs(-1.5)", 2.5),
        (" a / b * 100 ", 50),
    ],
)
def test_evaluate(expression, value):
    assert evaluate(expression, {"a": 2, "b": 4}) == value


@pytest.mark.parametrize(
    "expression",
    [
        "a / 0",
        "unknown + 1",
        "2 ** 9",
        "a.real",
        "__import__('os').system('dir')",
        "print(a)",
        "[a][0]",
        "a if a else 1",
        "'x' * 9",
        "True + 1",
        "1e308 * 10 / (a",
        "1e308 * 10",
        "max()",
        "(" * 200 + "a" + ")" * 200,
        "a" + " + a" * 200,
    ],
)
def test_evaluate_refuses_everything_else(expression):
    with pytest.raises(ValueError):
        evaluate(expression, {"a": 2})


def test_is_printed_needs_the_whole_number():
    assert is_printed(32765, "sales 32,765")
    assert is_printed(-1577, "(1,577)")
    assert is_printed(0.5, "up .5 percent")
    assert not is_printed(2765, "sales 32,765")
    assert not is_printed(5349, "5,349.5")


def test_calculate_keeps_track_of_the_sources():
    results = calculate(
        reply([SALES, INCOME], ("margin", "income / sales * 100"), ("half", "margin / 2")), CHUNKS
    )
    figures = [Figure("income", 5349.5, "A:p2:1"), Figure("sales", 32765, "A:p1:1")]
    assert [r.name for r in results] == ["margin", "half"]
    assert results[0].value == pytest.approx(16.327, abs=0.001)
    assert results[0].figures == figures
    assert results[1].figures == figures  # through margin


@pytest.mark.parametrize(
    "bad",
    [
        SALES | {"value": 99999},  # not printed there
        SALES | {"id": "A:p2:1"},  # printed in another chunk
        SALES | {"id": "B:p1:1"},  # not retrieved
        SALES | {"id": None},
        SALES | {"value": "32,765"},
        SALES | {"value": True},
        SALES | {"name": "net sales"},
    ],
)
def test_steps_with_an_unchecked_figure_are_left_out(bad):
    results = calculate(
        reply([bad, INCOME], ("margin", "income / sales"), ("double", "income * 2")), CHUNKS
    )
    assert [(r.name, r.value) for r in results] == [("double", 10699)]


def test_a_figure_in_another_piece_of_the_page_gets_that_piece():
    chunks = [*CHUNKS, make_chunk(1, "Total 10,936") | {"chunk_id": "A:p1:2"}]
    results = calculate(
        reply([{"name": "total", "value": 10936, "id": "A:p1:1"}], ("double", "total * 2")), chunks
    )
    assert results[0].figures == [Figure("total", 10936, "A:p1:2")]


def test_a_step_cannot_replace_a_figure():
    results = calculate(reply([SALES], ("sales", "1"), ("same", "sales * 1")), CHUNKS)
    assert [(r.name, r.value) for r in results] == [("same", 32765)]


@pytest.mark.parametrize(
    "text",
    [
        "no",
        "{}",
        '{"figures": [], "steps": []}',
        '{"figures": null, "steps": [1]}',
        '{"figures": [1], "steps": [1, {"name": 1, "expression": 2}]}',
    ],
)
def test_unusable_replies_give_no_results(text):
    assert calculate(text, CHUNKS) == []


def test_notes_give_the_result_and_its_sources():
    notes = format_notes(calculate(reply([SALES, INCOME], ("margin", "income / sales")), CHUNKS))
    assert "- margin = income / sales = 0.1633, from " in notes
    assert "income = 5,349.5 [A:p2:1], sales = 32,765 [A:p1:1]" in notes
    assert format_notes([]) == ""


def test_is_needed():
    assert is_needed("What is the quick ratio?", "")
    assert is_needed("How did it do?", "year over year change")
    assert not is_needed("Who are the primary customers of Boeing?", "customer names")


def test_prompt_shows_the_form_and_the_excerpts():
    prompt = build_prompt("Margin {x}?", "", CHUNKS)
    assert '{"figures": [], "steps": []}' in prompt
    assert "[A:p1:1] (3M 2018 10K, p. 1)" in prompt
    assert "Question: Margin {x}?" in prompt
