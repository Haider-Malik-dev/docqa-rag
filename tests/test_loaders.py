import re
from pathlib import Path

import pytest

from docqa.index import DocumentIndex, index_directory
from docqa.loaders import load_directory, load_file
from tests.fakes import HashingEmbedder, write_docx, write_pdf


def test_loads_markdown_and_text_with_relative_sources(tmp_path):
    (tmp_path / "guide.md").write_text("# Guide\n\nSome text.", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "notes.txt").write_text("Plain notes.", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")

    pages = load_directory(tmp_path)

    assert [(p.source, p.page) for p in pages] == [("guide.md", None), ("sub/notes.txt", None)]
    assert pages[1].text == "Plain notes."


def test_hidden_folders_and_installed_packages_are_not_documents(tmp_path):
    # `docqa ingest .` in a project folder used to index the licence and readme of every
    # package in .venv, and searches returned those.
    root = tmp_path / ".notes"  # a hidden folder that is asked for by name is read
    for name in (
        "guide.md",
        "._guide.md",
        ".git/description.txt",
        ".venv/lib/foo/LICENSE.txt",
        "env/lib/foo/LICENSE.txt",
        "site/node_modules/x/README.md",
        "site/about.md",
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("Some text.", encoding="utf-8")
    (root / "env" / "pyvenv.cfg").write_text("home = /usr/bin", encoding="utf-8")

    assert [p.source for p in load_directory(root)] == ["guide.md", "site/about.md"]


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


def test_document_types_that_are_not_read_are_named_in_a_warning(tmp_path, caplog):
    # "Indexed 1 files" used to be the only sign that the spreadsheets were not in the index.
    for name in ("leave.md", "old.doc", "rates.XLSX", "sub/rates.xlsx", "photo.jpg", "tool.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("25 days", encoding="utf-8")

    assert [p.source for p in load_directory(tmp_path)] == ["leave.md"]

    (record,) = caplog.records
    assert "Left out 2 .xlsx, 1 .doc, which docqa can't read" in record.getMessage()
    assert "old.doc" in record.getMessage()


def test_a_text_file_that_cannot_be_opened_does_not_stop_the_ingest(tmp_path, caplog, monkeypatch):
    # Windows refuses to open a file that another program has locked. A PDF like that was
    # skipped with a warning, but a text file ended the whole ingest with a traceback.
    (tmp_path / "leave.md").write_text("25 days", encoding="utf-8")
    (tmp_path / "locked.md").write_text("60 EUR", encoding="utf-8")
    open_file = Path.open

    def open_unless_locked(self, *args, **kwargs):
        if self.name == "locked.md":
            raise PermissionError(13, "Permission denied", str(self))
        return open_file(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_unless_locked)

    assert [p.source for p in load_directory(tmp_path)] == ["leave.md"]
    assert "locked.md: Permission denied" in caplog.text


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


def test_word_paragraphs_and_tables_are_read_in_order(tmp_path):
    write_docx(
        tmp_path / "leave.docx",
        "<w:p><w:pPr><w:tabs><w:tab w:val='left'/></w:tabs></w:pPr>"
        "<w:r><w:t>Leave </w:t></w:r><w:r><w:t>policy</w:t></w:r></w:p>"
        "<w:tbl>"
        "<w:tr><w:tc><w:p><w:r><w:t>Grade</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Days</w:t></w:r></w:p></w:tc></w:tr>"
        "<w:tr><w:tc><w:p><w:r><w:t>Senior</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>27</w:t></w:r></w:p></w:tc></w:tr>"
        "</w:tbl>"
        "<w:sdt><w:sdtContent><w:p><w:r><w:t>Café days:</w:t><w:tab/><w:t>Ask HR.</w:t></w:r></w:p>"
        "</w:sdtContent></w:sdt>",
    )

    pages = load_directory(tmp_path)

    assert [(p.source, p.page) for p in pages] == [("leave.docx", None)]
    assert pages[0].text == "Leave policy\n\nGrade | Days\nSenior | 27\n\nCafé days:\tAsk HR."


def test_deleted_and_repeated_word_text_is_left_out(tmp_path):
    # Tracked changes keep the old text in the file, and a text box is stored twice.
    write_docx(
        tmp_path / "leave.docx",
        "<w:p><w:r><w:t>You get </w:t></w:r>"
        "<w:del><w:r><w:delText>20</w:delText></w:r></w:del>"
        "<w:ins><w:r><w:t>25</w:t></w:r></w:ins><w:r><w:t> days.</w:t></w:r>"
        "<w:moveFrom><w:r><w:t>Moved.</w:t></w:r></w:moveFrom></w:p>"
        "<w:p><w:r><mc:AlternateContent>"
        "<mc:Choice><w:txbxContent><w:p><w:r><w:t>Note.</w:t></w:r></w:p></w:txbxContent></mc:Choice>"
        "<mc:Fallback><w:txbxContent><w:p><w:r><w:t>Note.</w:t></w:r></w:p></w:txbxContent>"
        "</mc:Fallback></mc:AlternateContent></w:r></w:p>",
        main_part="word/document2.xml",
    )

    assert load_file(tmp_path / "leave.docx")[0].text.split() == [
        "You",
        "get",
        "25",
        "days.",
        "Note.",
    ]


def test_unreadable_word_files_are_skipped_with_a_warning(tmp_path, caplog):
    (tmp_path / "locked.docx").write_bytes(b"\xd0\xcf\x11\xe0 a password-protected file")
    write_docx(tmp_path / "blank.docx", "<w:p/>")
    (tmp_path / "~$open.docx").write_bytes(b"Owner")
    (tmp_path / "ok.md").write_text("Fine.", encoding="utf-8")

    assert [p.source for p in load_directory(tmp_path)] == ["ok.md"]
    assert "locked.docx" in caplog.text
    assert "blank.docx" in caplog.text
    assert "~$open.docx" not in caplog.text


def test_missing_directory_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        load_directory(tmp_path / "nope")


def test_unsupported_file_type_raises(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError):
        load_file(path)
