import io
from http.client import IncompleteRead

import pytest

from ingest import download


def fake_responses(monkeypatch, *responses):
    """Make urlopen return (or raise) each response in turn, without real sleeping."""
    queue = list(responses)

    def urlopen(url, timeout):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return io.BytesIO(item)

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)


def test_fetch_retries_then_skips_existing(tmp_path, monkeypatch):
    fake_responses(monkeypatch, IncompleteRead(b"%PDF"), b"<html>blocked", b"%PDF-1.7")
    dest = tmp_path / "pdfs" / "a.pdf"
    assert download.fetch("u", dest, b"%PDF") is True
    assert dest.read_bytes() == b"%PDF-1.7"
    assert download.fetch("u", dest, b"%PDF") is False


def test_fetch_failure_leaves_no_file(tmp_path, monkeypatch):
    fake_responses(monkeypatch, b"<html>", OSError("down"))
    with pytest.raises(OSError):
        download.fetch("u", tmp_path / "a.pdf", b"%PDF", attempts=2)
    assert list(tmp_path.iterdir()) == []


def test_document_names_are_unique_and_safe():
    rows = [{"doc_name": "B_2018_10K"}, {"doc_name": "A"}, {"doc_name": "A"}]
    assert download.document_names(rows) == ["A", "B_2018_10K"]
    with pytest.raises(ValueError):
        download.document_names([{"doc_name": "../evil"}])


def test_load_questions(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text('{"question": "é"}\n\n', encoding="utf-8")
    assert download.load_questions(path) == [{"question": "é"}]
