import pytest

from ingest.index import index_chunks, open_collection


def make_chunk(number, text="some text", overlap=""):
    return {
        "chunk_id": f"3M_2018_10K:p{number}:1",
        "company": "3M",
        "fiscal_year": 2018,
        "page": number,
        "overlap": overlap,
        "text": text,
    }


class FakeEmbed:
    """Record the texts it is given and return a distinct vector for each number of words."""

    def __init__(self):
        self.texts = []

    def __call__(self, texts):
        self.texts += texts
        return [[1.0, float(len(t.split()))] for t in texts]


@pytest.fixture
def collection(tmp_path):
    return open_collection(tmp_path / "chroma")


def test_stores_text_and_metadata_but_embeds_the_overlap_too(collection):
    embed = FakeEmbed()
    assert index_chunks(collection, [make_chunk(1, "net sales", "before")], embed, 2) == 1
    assert embed.texts == ["before\nnet sales"]
    stored = collection.get()
    assert stored["ids"] == ["3M_2018_10K:p1:1"]
    assert stored["documents"] == ["net sales"]
    assert stored["metadatas"] == [
        {"company": "3M", "fiscal_year": 2018, "page": 1, "overlap": "before"}
    ]


def test_rerun_embeds_only_changes_and_removes_stale_chunks(collection):
    index_chunks(collection, [make_chunk(n) for n in range(1, 6)], FakeEmbed(), 2)
    chunks = [make_chunk(1), make_chunk(2, "new text"), make_chunk(3, overlap="new"), make_chunk(9)]
    assert index_chunks(collection, chunks, FakeEmbed(), 2) == 3
    assert set(collection.get()["ids"]) == {c["chunk_id"] for c in chunks}
    assert index_chunks(collection, chunks, FakeEmbed(), 2) == 0


def test_interrupted_run_resumes(collection):
    chunks = [make_chunk(n) for n in range(1, 6)]
    calls = []

    def failing(texts):
        calls.append(texts)
        if len(calls) == 2:
            raise MemoryError
        return FakeEmbed()(texts)

    with pytest.raises(MemoryError):
        index_chunks(collection, chunks, failing, 2)
    assert index_chunks(collection, chunks, FakeEmbed(), 2) == 3
    assert collection.count() == 5


def test_query_filters_by_metadata(collection):
    index_chunks(collection, [make_chunk(1), make_chunk(2)], FakeEmbed(), 2)
    found = collection.query(query_embeddings=[[1.0, 2.0]], n_results=2, where={"page": 2})
    assert found["ids"] == [["3M_2018_10K:p2:1"]]
