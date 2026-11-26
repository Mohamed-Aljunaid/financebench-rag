"""The LangGraph agent: analyse, retrieve, check and search again, calculate, answer."""

from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent import analysis, calculate, evidence, lookups
from agent.analysis import Analysis
from agent.calculate import Calculation
from rag.pipeline import Answer, answer_from_chunks

PAGES = 8  # for a single lookup; the baseline uses 5
PAGES_EACH = 3  # per lookup when there are several
MAX_RETRIES = 2


class State(TypedDict, total=False):
    """What the nodes share."""

    question: str
    analysis: Analysis
    chunks: list[dict]  # everything retrieved, without repeats
    missing: list[str]  # searches for evidence that was not found
    retries: int
    calculations: list[Calculation]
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

    def compute(state: State) -> State:
        question, chunks, needed = state["question"], state["chunks"], state["analysis"].needed
        if not chunks or not calculate.is_needed(question, needed):
            return {"calculations": []}
        reply = generate(calculate.build_prompt(question, needed, chunks))
        return {"calculations": calculate.calculate(reply, chunks)}

    def answer(state: State) -> State:
        notes = calculate.format_notes(state["calculations"])
        return {"answer": answer_from_chunks(state["question"], state["chunks"], generate, notes)}

    def after_check(state: State) -> str:
        return "search_again" if state["missing"] else "compute"

    def after_search(state: State) -> str:
        return "check" if state["retries"] < MAX_RETRIES else "compute"

    graph = StateGraph(State)
    graph.add_node("analyse", analyse)
    graph.add_node("retrieve", retrieve)
    graph.add_node("check", check)
    graph.add_node("search_again", search_again)
    graph.add_node("compute", compute)
    graph.add_node("write_answer", answer)
    graph.add_edge(START, "analyse")
    graph.add_edge("analyse", "retrieve")
    graph.add_edge("retrieve", "check")
    graph.add_conditional_edges("check", after_check, ["search_again", "compute"])
    graph.add_conditional_edges("search_again", after_search, ["check", "compute"])
    graph.add_edge("compute", "write_answer")
    graph.add_edge("write_answer", END)
    return graph.compile(name="agent")
