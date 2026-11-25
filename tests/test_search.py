import pytest

from eval.retrieval import evidence_pages, recall
from ingest.index import index_chunks, open_collection
from retrieval.search import Retriever, extract_filters, fuse, tokenize

COMPANIES = {"3M", "Johnson & Johnson", "American Express", "PepsiCo", "Pfizer", "MGM Resorts"}


@pytest.mark.parametrize(
    "question, companies, years",
    [
        ("What is the FY2018 capex for 3M?", {"3M"}, {2018}),
        ("From FY21 to FY'22, is JnJ growing?", {"Johnson & Johnson"}, {2021, 2022}),
        ("For Pfizer, Q22023 revenues?", {"Pfizer"}, {2023}),
        ("Pepsico's outlook as of FY2023Q1", {"PepsiCo"}, {2023}),
        ("Does AMEX beat MGM?", {"American Express", "MGM Resorts"}, set()),
        ("Did it pay $3m or 1.3m?", set(), set()),
    ],
)
def test_extract_filters(question, companies, years):
    assert extract_filters(question, COMPANIES) == (companies, years)


def test_tokenize_drops_stopwords():
    assert tokenize("What is the Net PP&E, please?") == ["net", "pp", "e"]


def test_fuse_prefers_items_ranked_well_in_both():
    assert fuse([[1, 2, 3], [2, 4]]) == [2, 1, 4, 3]


def make_chunk(doc, company, year, page, text, piece=1):
    return {
        "chunk_id": f"{doc}:p{page}:{piece}",
        "company": company,
        "fiscal_year": year,
        "doc_name": doc,
        "page": page,
        "overlap": "",
        "text": text,
    }


@pytest.fixture
def retriever(tmp_path):
    chunks = [
        make_chunk("3M_2018", "3M", 2018, 1, "inventory balance"),
        make_chunk("3M_2018", "3M", 2018, 2, "capital expenditure heading"),
        make_chunk("3M_2018", "3M", 2018, 2, "1577 million", piece=2),
        make_chunk("3M_2022", "3M", 2022, 1, "capital expenditure table"),
        make_chunk("PFE_2018", "Pfizer", 2018, 1, "capital expenditure table"),
        make_chunk("PFE_2018", "Pfizer", 2018, 2, "vaccines"),
        make_chunk("PFE_2018", "Pfizer", 2018, 3, "dividends"),
    ]
    collection = open_collection(tmp_path / "chroma")
    index_chunks(collection, chunks, lambda texts: [[1.0, 0.0]] * len(texts), 3)
    return Retriever(collection, lambda question: [1.0, 0.0])


def pages(chunks):
    return [(c["doc_name"], c["page"]) for c in chunks]


def test_search_filters_and_returns_whole_pages(retriever):
    found = retriever.search("capital expenditure of 3M in FY2018?", k=2)
    assert {doc for doc, _ in pages(found)} == {"3M_2018"}
    assert [c["chunk_id"] for c in found if c["page"] == 2] == ["3M_2018:p2:1", "3M_2018:p2:2"]


def test_search_ignores_a_year_the_company_has_no_document_for(retriever):
    found = retriever.search("3M capital expenditure in 2021", k=9)
    assert set(pages(found)) == {("3M_2018", 1), ("3M_2018", 2), ("3M_2022", 1)}


def test_search_without_filters_covers_everything_and_respects_k(retriever):
    assert len(set(pages(retriever.search("vaccines", k=9)))) == 6
    assert set(pages(retriever.search("vaccines", k=1))) == {("PFE_2018", 2)}


def test_search_with_an_explicit_filter_ignores_the_question(retriever):
    wanted = {"company": {"Pfizer"}, "fiscal_year": {2018}}
    found = retriever.search("3M capital expenditure in 2022", k=9, wanted=wanted)
    assert {doc for doc, _ in pages(found)} == {"PFE_2018"}


def test_fiscal_years_per_company(retriever):
    assert retriever.fiscal_years == {"3M": {2018, 2022}, "Pfizer": {2018}}


def test_search_with_no_usable_keywords_still_works(retriever):
    assert len(set(pages(retriever.search("what is it?", k=3)))) == 3


def test_recall_counts_evidence_from_page_one():
    evidence = evidence_pages(
        {
            "evidence": [
                {"doc_name": "A", "evidence_page_num": 0},
                {"doc_name": "A", "evidence_page_num": 4},
            ]
        }
    )
    assert evidence == {("A", 1), ("A", 5)}
    assert recall([("A", 1), ("B", 5)], evidence) == 0.5
