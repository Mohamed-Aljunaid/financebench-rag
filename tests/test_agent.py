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


def test_graph_gives_the_same_answer_and_prompt_as_the_baseline():
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return "It was 5 [3M_2018_10K:p60:1] [FAKE:p1:1]."

    baseline = answer_question("Capex?", lambda q: CHUNKS, generate)
    agent = build_graph(lambda q: CHUNKS, generate).invoke({"question": "Capex?"})
    assert agent["answer"] == baseline
    assert prompts[0] == prompts[1]


def test_graph_searches_for_the_question_and_drops_repeated_chunks():
    searched = []

    def search(query):
        searched.append(query)
        return CHUNKS + CHUNKS

    state = build_graph(search, lambda prompt: "ok").invoke({"question": "Capex?"})
    assert searched == ["Capex?"]
    assert state["chunks"] == CHUNKS


def test_graph_without_results_says_not_found():
    state = build_graph(lambda q: [], lambda prompt: "made up").invoke({"question": "q"})
    assert state["answer"].text == NOT_FOUND
