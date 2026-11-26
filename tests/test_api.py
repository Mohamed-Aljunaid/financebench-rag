import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from llm.base import LLMError


def make_chunk(doc, page, piece=1):
    return {
        "chunk_id": f"{doc}:p{page}:{piece}",
        "company": "3M",
        "fiscal_year": 2018,
        "doc_type": "10k",
        "doc_name": doc,
        "page": page,
        "overlap": "previous page",
        "text": f"text of {doc} page {page}",
    }


class FakeRetriever:
    fiscal_years = {"3M": {2018}}
    chunks = [make_chunk("B", 1), make_chunk("A", 2), make_chunk("A", 2, 2), make_chunk("A", 7)]

    def search(self, question, k=5, wanted=None):
        return self.chunks[1:3]


class FakeLLM:
    reply = "Capex was 5 [A:p2:1] [FAKE:p1:1]."

    def generate(self, prompt):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(llm):
    with TestClient(create_app(lambda: (FakeRetriever(), llm))) as client:
        yield client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_documents_are_sorted_with_page_counts(client):
    assert client.get("/documents").json() == [
        {"doc_name": "A", "company": "3M", "fiscal_year": 2018, "doc_type": "10k", "pages": 2},
        {"doc_name": "B", "company": "3M", "fiscal_year": 2018, "doc_type": "10k", "pages": 1},
    ]


@pytest.mark.parametrize("mode", ["baseline", "agent"])
def test_ask_returns_verified_citations_and_the_chunks(client, mode):
    body = client.post("/ask", json={"question": "Capex?", "mode": mode}).json()
    assert body["answer"] == "Capex was 5 [3M 2018 10K, p. 2]."
    assert body["mode"] == mode
    assert [c["chunk_id"] for c in body["citations"]] == ["A:p2:1"]
    assert body["citations"][0]["label"] == "3M 2018 10K, p. 2"
    assert body["dropped"] == ["FAKE:p1:1"]
    assert [c["chunk_id"] for c in body["chunks"]] == ["A:p2:1", "A:p2:2"]
    assert "overlap" not in body["chunks"][0]


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "x" * 1001},
        {"question": "q", "mode": "other"},
        {"mode": "agent"},
        {"question": 5},
    ],
)
def test_bad_requests_are_refused(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_model_failure_is_a_503(client, llm):
    llm.reply = LLMError("quota")
    response = client.post("/ask", json={"question": "q"})
    assert response.status_code == 503
    assert "quota" in response.json()["detail"]


def test_cors_allows_only_the_local_frontend(client):
    allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
    other = client.get("/health", headers={"Origin": "https://example.com"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-origin" not in other.headers
