"""The LangGraph agent: analyse, retrieve, check the evidence and search again, answer."""

from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent import analysis, evidence, lookups
from agent.analysis import Analysis
from rag.pipeline import Answer, answer_from_chunks

PAGES = 5  # for a single lookup, like the baseline
PAGES_EACH = 3  # per lookup when there are several
MAX_RETRIES = 2


class State(TypedDict, total=False):
    """What the nodes share."""

    question: str
    analysis: Analysis
    chunks: list[dict]  # everything retrieved, without repeats
    missing: list[str]  # searches for evidence that was not found
    retries: int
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
        reply = generate(analysis.build_prompt(question, companies))
        return {"analysis": analysis.parse_analysis(reply, question, companies), "retries": 0}

    def find(wanted: Analysis, seen: list[dict]) -> list[dict]:
        planned = lookups.plan(wanted, fiscal_years)
        pages = PAGES if len(planned) == 1 else PAGES_EACH
        return lookups.run(planned, search, pages, {(c["doc_name"], c["page"]) for c in seen})

    def retrieve(state: State) -> State:
        return {"chunks": find(state["analysis"], [])}

    def check(state: State) -> State:
        question, chunks = state["question"], state["chunks"]
        reply = generate(evidence.build_prompt(question, state["analysis"].needed, chunks))
        return {"missing": evidence.parse_missing(reply, question, chunks)}

    def search_again(state: State) -> State:
        retries = state["retries"] + 1
        # The last retry looks in every year, because filings also report on other years.
        years = state["analysis"].years if retries < MAX_RETRIES else []
        wanted = Analysis(state["missing"], state["analysis"].companies, years)
        return {"chunks": state["chunks"] + find(wanted, state["chunks"]), "retries": retries}

    def answer(state: State) -> State:
        return {"answer": answer_from_chunks(state["question"], state["chunks"], generate)}

    def after_check(state: State) -> str:
        return "search_again" if state["missing"] else "write_answer"

    def after_search(state: State) -> str:
        return "check" if state["retries"] < MAX_RETRIES else "write_answer"

    graph = StateGraph(State)
    graph.add_node("analyse", analyse)
    graph.add_node("retrieve", retrieve)
    graph.add_node("check", check)
    graph.add_node("search_again", search_again)
    graph.add_node("write_answer", answer)
    graph.add_edge(START, "analyse")
    graph.add_edge("analyse", "retrieve")
    graph.add_edge("retrieve", "check")
    graph.add_conditional_edges("check", after_check, ["search_again", "write_answer"])
    graph.add_conditional_edges("search_again", after_search, ["check", "write_answer"])
    graph.add_edge("write_answer", END)
    return graph.compile()
