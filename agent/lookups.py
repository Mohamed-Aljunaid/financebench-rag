"""Turn an analysis into separate searches, one per sub-question, company and year."""

from collections.abc import Callable

from agent.analysis import Analysis

Filter = dict[str, set]


def plan(analysis: Analysis, fiscal_years: dict[str, set[int]]) -> list[tuple[str, Filter | None]]:
    """List the searches to make, given the fiscal years each company has documents for.

    Years without a document are left out. None lets the search find the filter itself.
    """
    lookups: list[tuple[str, Filter | None]] = []
    for query in analysis.queries:
        for company in analysis.companies:
            years = [y for y in analysis.years if y in fiscal_years[company]]
            lookups += [(query, {"company": {company}, "fiscal_year": {y}}) for y in years]
            if not years:
                lookups.append((query, {"company": {company}}))
        if not analysis.companies:
            lookups.append((query, None))
    return lookups


def run(
    lookups: list[tuple[str, Filter | None]], search: Callable[..., list[dict]], pages: int
) -> list[dict]:
    """Run the searches and merge them, without repeated chunks."""
    found = {c["chunk_id"]: c for query, wanted in lookups for c in search(query, pages, wanted)}
    return list(found.values())
