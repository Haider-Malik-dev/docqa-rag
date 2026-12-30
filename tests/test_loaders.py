import re

import pytest

from docqa.index import DocumentIndex, index_directory
from docqa.loaders import load_directory, load_file
from tests.fakes import HashingEmbedder, write_pdf


def test_loads_markdown_and_text_with_relative_sources(tmp_path):
    (tmp_path / "guide.md").write_text("# Guide\n\nSome text.", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "notes.txt").write_text("Plain notes.", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")

    pages = load_directory(tmp_path)

    assert [(p.source, p.page) for p in pages] == [("guide.md", None), ("sub/notes.txt", None)]
    assert pages[1].text == "Plain notes."


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_text_files_saved_by_windows_editors_are_decoded(tmp_path, encoding):
    # Windows PowerShell's `>` writes UTF-16 and Notepad's "ANSI" is cp1252. Both used to be
    # indexed as mostly unreadable characters.
    text = "Café allowance: £45 per month.\n\nClaim it by the 5th."
    (tmp_path / "notes.txt").write_text(text, encoding=encoding)

    assert [p.text for p in load_directory(tmp_path)] == [text]


def test_a_utf8_file_with_a_few_bad_bytes_is_still_read_as_utf8(tmp_path, caplog):
    # A download that stopped in the middle of a character made the whole file unreadable:
    # it was decoded as cp1252, so every Urdu word was indexed as "Ø³Ø§Ù„".
    text = "سالانہ چھٹیاں پچیس دن ہیں\u06d4"
    (tmp_path / "leave.txt").write_bytes(text.encode("utf-8")[:-1])

    assert [p.text for p in load_directory(tmp_path)] == [text[:-1] + "\ufffd"]
    assert "leave.txt" in caplog.text


def test_empty_text_file_is_skipped(tmp_path):
    (tmp_path / "empty.md").write_text("  \n", encoding="utf-8")
    assert load_directory(tmp_path) == []


def test_pdf_keeps_page_numbers_and_skips_blank_pages(tmp_path):
    write_pdf(tmp_path / "policy.pdf", ["Hello from page one", "", "Page three text"])

    pages = load_file(tmp_path / "policy.pdf", "policy.pdf")

    assert [p.page for p in pages] == [1, 3]
    assert "page one" in pages[0].text
    assert "three" in pages[1].text


def test_scanned_pdf_without_text_is_named_in_a_warning(tmp_path, caplog):
    # Pages that are only images have no text to extract. The file used to be left out of
    # the index without a word.
    write_pdf(tmp_path / "scan.pdf", ["", ""])
    write_pdf(tmp_path / "policy.pdf", ["Page one", ""])

    pages = load_directory(tmp_path)

    assert [p.source for p in pages] == ["policy.pdf"]
    assert "scan.pdf" in caplog.text
    assert "policy.pdf" not in caplog.text


def test_half_a_character_does_not_stop_the_ingest(tmp_path):
    # One such PDF, or one such file name, used to end the ingest of the whole folder with a
    # UnicodeEncodeError.
    write_pdf(tmp_path / "leave.pdf", ["25 days !"], exclamation_mark="D83D")
    write_pdf(tmp_path / "whole.pdf", ["25 days !"], exclamation_mark="D83DDE00")
    (tmp_path / "caf\udce9.md").write_text("Lunch is free.", encoding="utf-8")

    index_directory(tmp_path, HashingEmbedder()).save(tmp_path / "index")

    saved = DocumentIndex.load(tmp_path / "index", HashingEmbedder())
    assert {c.source: c.text for c in saved.chunks} == {
        "caf\ufffd.md": "Lunch is free.",
        "leave.pdf": "25 days \ufffd",
        "whole.pdf": "25 days \N{GRINNING FACE}",
    }


def test_broken_pdf_is_skipped_not_fatal(tmp_path, caplog):
    (tmp_path / "broken.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "ok.md").write_text("Fine.", encoding="utf-8")

    pages = load_directory(tmp_path)

    assert [p.source for p in pages] == ["ok.md"]
    assert "broken.pdf" in caplog.text


def test_damaged_pdf_that_crashes_the_parser_is_skipped(tmp_path, caplog):
    # The page tree is fine but a stream has no length. pypdf raises a TypeError for
    # this one, not a PdfReadError.
    write_pdf(tmp_path / "damaged.pdf", ["Some text"])
    data = (tmp_path / "damaged.pdf").read_bytes()
    damaged = re.sub(rb"/Length \d+", b"/Length null", data)
    assert damaged != data
    (tmp_path / "damaged.pdf").write_bytes(damaged)
    (tmp_path / "ok.md").write_text("Fine.", encoding="utf-8")

    pages = load_directory(tmp_path)

    assert [p.source for p in pages] == ["ok.md"]
    assert "damaged.pdf" in caplog.text


def test_missing_directory_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        load_directory(tmp_path / "nope")


def test_unsupported_file_type_raises(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError):
        load_file(path)
