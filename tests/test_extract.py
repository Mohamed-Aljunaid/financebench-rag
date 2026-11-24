import pymupdf

from ingest.extract import extract_pages


def test_pages_count_from_one_and_keep_blank_pages(tmp_path):
    path = tmp_path / "a.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Revenue 100")
        pdf.new_page()
        pdf.new_page().insert_text((72, 72), "Net income 5")
        pdf.save(path)
    pages = extract_pages(path)
    assert [p["page"] for p in pages] == [1, 2, 3]
    assert [p["text"].strip() for p in pages] == ["Revenue 100", "", "Net income 5"]
