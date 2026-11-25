"""The LangGraph agent: analyse the question, retrieve, answer."""

from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag.pipeline import Answer, answer_from_chunks


class State(TypedDict, total=False):
    """What the nodes share."""

    question: str
    queries: list[str]  # what to search for
    chunks: list[dict]  # everything retrieved, without repeats
    answer: Answer


def build_graph(
    search: Callable[[str], list[dict]], generate: Callable[[str], str]
) -> CompiledStateGraph:
    """Build the agent from a search function and an LLM."""

    def analyse(state: State) -> State:
        return {"queries": [state["question"]]}

    def retrieve(state: State) -> State:
        found = {c["chunk_id"]: c for query in state["queries"] for c in search(query)}
        return {"chunks": list(found.values())}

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
