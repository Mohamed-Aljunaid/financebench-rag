"""Turn an analysis into separate searches, one per sub-question, company and year."""

from collections import defaultdict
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
    lookups: list[tuple[str, Filter | None]],
    search: Callable[..., list[dict]],
    pages: int,
    seen: set[tuple[str, int]],
) -> list[dict]:
    """Run the searches for that many pages each and merge them, without repeated chunks.

    Pages (document, page number) already seen are skipped, so a retry looks further down.
    """
    found: dict[str, dict] = {}
    for query, wanted in lookups:
        new = defaultdict(list)
        for chunk in search(query, pages + len(seen), wanted):
            page = (chunk["doc_name"], chunk["page"])
            if page not in seen:
                new[page].append(chunk)
        for page in list(new)[:pages]:
            found |= {c["chunk_id"]: c for c in new[page]}
    return list(found.values())
