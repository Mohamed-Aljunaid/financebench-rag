"""The LangGraph agent: analyse the question, retrieve, answer."""

from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent import lookups
from agent.analysis import Analysis, build_prompt, parse_analysis
from rag.pipeline import Answer, answer_from_chunks

PAGES = 5  # for a single lookup, like the baseline
PAGES_EACH = 3  # per lookup when there are several


class State(TypedDict, total=False):
    """What the nodes share."""

    question: str
    analysis: Analysis
    chunks: list[dict]  # everything retrieved, without repeats
    answer: Answer


def build_graph(
    search: Callable[..., list[dict]],
    generate: Callable[[str], str],
    fiscal_years: dict[str, set[int]],
) -> CompiledStateGraph:
    """Build the agent from a search function, an LLM and the index's fiscal years.

    fiscal_years holds the years that each company has documents for.
    """
    companies = set(fiscal_years)

    def analyse(state: State) -> State:
        question = state["question"]
        reply = generate(build_prompt(question, companies))
        return {"analysis": parse_analysis(reply, question, companies)}

    def retrieve(state: State) -> State:
        planned = lookups.plan(state["analysis"], fiscal_years)
        pages = PAGES if len(planned) == 1 else PAGES_EACH
        return {"chunks": lookups.run(planned, search, pages)}

    def answer(state: State) -> State:
        return {"answer": answer_from_chunks(state["question"], state["chunks"], generate)}

    graph = StateGraph(State)
    graph.add_node("analyse", analyse)
    graph.add_node("retrieve", retrieve)
    graph.add_node("write_answer", answer)
    graph.add_edge(START, "analyse")
    graph.add_edge("analyse", "retrieve")
    graph.add_edge("retrieve", "write_answer")
    graph.add_edge("write_answer", END)
    return graph.compile()
