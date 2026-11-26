"""Hybrid search: vector and BM25 results, filtered by company and year, then fused."""

import re
from collections import defaultdict
from collections.abc import Callable

import chromadb
from langsmith import traceable
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import settings
from ingest.index import open_collection
from retrieval.expand import expand

# bge models expect this before a question, but not before a passage.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES = 50  # results taken from each search before fusing

# shortcut: short names for the 10-company subset only, extend when COMPANIES grows
ALIASES = {
    "jnj": "Johnson & Johnson",
    "j&j": "Johnson & Johnson",
    "amex": "American Express",
    "mgm": "MGM Resorts",
}

# Common words, including the instructions that FinanceBench adds to its questions.
STOPWORDS = frozenset(
    "a an and answer any are as at based be by can company did do does following for from give "
    "had has have how i if in information is it its like not of on only or please question "
    "relying response shown details state explain that the then this to use used using was were "
    "what which why with would you your".split()
)


def extract_filters(question: str, companies: set[str]) -> tuple[set[str], set[int]]:
    """Find the known companies and the fiscal years a question mentions."""
    lower = question.lower()
    names = {c.lower(): c for c in companies}
    names |= {alias: c for alias, c in ALIASES.items() if c in companies}
    found = {
        company
        for name, company in names.items()
        if re.search(rf"(?<![\w$.]){re.escape(name)}(?!\w)", lower)
    }
    years = {int(y) for y in re.findall(r"20\d\d(?!\d)", lower)}
    years |= {2000 + int(y) for y in re.findall(r"fy\s?'?(\d\d)(?!\d)", lower)}
    return found, years


def tokenize(text: str) -> list[str]:
    """Split text into lower-case words for BM25, without the stopwords."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def fuse(rankings: list[list[int]], constant: int = 60) -> list[int]:
    """Reciprocal rank fusion: merge rankings, best first."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1 / (constant + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    """Search the index. Holds the chunks and the BM25 statistics in memory."""

    def __init__(self, collection: chromadb.Collection, embed: Callable[[str], list[float]]):
        self.collection = collection
        self.embed = embed
        stored = collection.get(include=["documents", "metadatas"])
        self.chunks = [
            {"chunk_id": i, "text": text, **metadata}
            for i, text, metadata in zip(stored["ids"], stored["documents"], stored["metadatas"])
        ]
        self.position = {c["chunk_id"]: n for n, c in enumerate(self.chunks)}
        self.fiscal_years: dict[str, set[int]] = defaultdict(set)  # per company
        for chunk in self.chunks:
            self.fiscal_years[chunk["company"]].add(chunk["fiscal_year"])
        self.by_page = defaultdict(list)
        for chunk in sorted(self.chunks, key=lambda c: int(c["chunk_id"].split(":")[-1])):
            self.by_page[chunk["doc_name"], chunk["page"]].append(chunk)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def _filter(self, question: str) -> dict[str, set]:
        """Build the metadata filter, leaving out years no matching document has."""
        companies, years = extract_filters(question, set(self.fiscal_years))
        wanted = {"company": companies} if companies else {}
        years &= set().union(*(self.fiscal_years[c] for c in companies or self.fiscal_years))
        return wanted | ({"fiscal_year": years} if years else {})

    def _vector(self, question: str, wanted: dict[str, set]) -> list[int]:
        """Rank chunks by embedding similarity."""
        clauses = [{field: {"$in": list(values)}} for field, values in wanted.items()]
        where = {"$and": clauses} if len(clauses) > 1 else (clauses or [None])[0]
        found = self.collection.query(
            query_embeddings=[self.embed(question)], n_results=CANDIDATES, where=where, include=[]
        )
        return [self.position[i] for i in found["ids"][0]]

    def _keyword(self, question: str, wanted: dict[str, set]) -> list[int]:
        """Rank chunks by BM25, leaving out those that share no word with the question."""
        scores = self.bm25.get_scores(tokenize(question))
        allowed = [
            n
            for n, c in enumerate(self.chunks)
            if scores[n] > 0 and all(c[field] in values for field, values in wanted.items())
        ]
        return sorted(allowed, key=lambda n: -scores[n])[:CANDIDATES]

    @traceable(run_type="retriever", name="search")
    def search(
        self, question: str, k: int = 5, wanted: dict[str, set] | None = None
    ) -> list[dict]:
        """Return every chunk of the k best pages, best page first.

        wanted gives the allowed values per metadata field; by default the question decides.
        """
        if wanted is None:
            wanted = self._filter(question)  # from the question as asked, not the added terms
        query = expand(question)
        ranked = fuse([self._vector(query, wanted), self._keyword(query, wanted)])
        # Whole pages, because a table and its heading are often in different chunks.
        pages = dict.fromkeys((self.chunks[n]["doc_name"], self.chunks[n]["page"]) for n in ranked)
        return [chunk for page in list(pages)[:k] for chunk in self.by_page[page]]


def load_retriever() -> Retriever:
    """Open the index and load the embedding model."""
    model = SentenceTransformer(settings.embedding_model, device="cpu")

    def embed(question: str) -> list[float]:
        return model.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()

    return Retriever(open_collection(settings.chroma_dir), embed)
