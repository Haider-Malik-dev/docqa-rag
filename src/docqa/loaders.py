from __future__ import annotations

import codecs
import logging
import os
from collections.abc import Iterator
from pathlib import Path

from pypdf import PdfReader

from docqa.models import Page
from docqa.word import read_docx

log = logging.getLogger(__name__)

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".docx"}


def load_directory(root: Path) -> list[Page]:
    """Load every supported file under `root`, recursively.

    Sources are stored relative to `root` with forward slashes so an index
    built on Windows still reads sensibly on Linux and vice versa. Hidden files
    and folders and installed packages are left out.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")

    pages: list[Page] = []
    for path in sorted(_files(root)):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        source = _without_half_characters(path.relative_to(root).as_posix())
        pages.extend(load_file(path, source))
    return pages


def _files(root: Path) -> Iterator[Path]:
    for folder, subfolders, names in os.walk(root):
        # Changing the list in place keeps os.walk out of the folders that are dropped. The
        # licences and readmes in them would otherwise be indexed as if they were documents.
        subfolders[:] = [name for name in subfolders if not _is_tool_folder(Path(folder, name))]
        for name in names:
            # Word keeps a "~$" file next to a document while it is open. macOS writes a "._"
            # one with the same suffix next to every file on a USB stick or network drive.
            if not name.startswith((".", "~$")) and Path(folder, name).is_file():
                yield Path(folder, name)


def _is_tool_folder(path: Path) -> bool:
    return (
        path.name.startswith(".") or path.name == "node_modules" or (path / "pyvenv.cfg").is_file()
    )


def load_file(path: Path, source: str | None = None) -> list[Page]:
    source = source or path.name
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path, source)
    if suffix == ".docx":
        return _load_docx(path, source)
    if suffix in TEXT_SUFFIXES:
        text = _read_text(path)
        return [Page(source=source, text=text)] if text.strip() else []
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _read_text(path: Path) -> str:
    """Read UTF-8, or one of the other two encodings Windows editors and shells write."""
    with path.open("rb") as file:
        start = file.read(2)
    if start in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE):
        return path.read_text(encoding="utf-16", errors="replace")
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        pass
    # A UTF-8 file with a few bad bytes, for example one cut off in the middle of a
    # character, is still UTF-8. In a cp1252 file almost every accented letter is a bad byte.
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    bad = text.count("\ufffd")
    good = sum(not char.isascii() for char in text) - bad
    if good > bad:
        log.warning("%s has bytes that aren't valid UTF-8; %d were replaced", path, bad)
        return text
    return path.read_text(encoding="cp1252", errors="replace")


def _without_half_characters(text: str) -> str:
    """Replace lone UTF-16 surrogates, which can't be embedded or saved, with U+FFFD.

    Some PDFs map a symbol to half of a surrogate pair, and Python reads a file name that
    isn't valid UTF-8 as one. Two halves next to each other are joined.
    """
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def _load_pdf(path: Path, source: str) -> list[Page]:
    # One broken PDF shouldn't abort a whole ingest run, so log and move on. The net is
    # wide on purpose: besides PdfReadError, pypdf raises TypeError or AssertionError on
    # some damaged files, and DependencyError on AES-encrypted ones.
    try:
        reader = PdfReader(path)
        texts = [_without_half_characters(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:
        log.warning("Skipping %s: %s: %s", path, type(exc).__name__, exc)
        return []

    pages = [
        Page(source=source, page=number, text=text)
        for number, text in enumerate(texts, start=1)
        if text.strip()
    ]
    if not pages:
        log.warning("Skipping %s: no text in it. Scanned pages need OCR first.", path)
    return pages


def _load_docx(path: Path, source: str) -> list[Page]:
    # Password-protected files aren't zip files, and a damaged one can fail in several ways.
    try:
        text = read_docx(path)
    except Exception as exc:
        log.warning("Skipping %s: %s: %s", path, type(exc).__name__, exc)
        return []
    if not text.strip():
        log.warning("Skipping %s: no text in it.", path)
        return []
    # Where a page ends is decided when Word lays the document out, so there is no number.
    return [Page(source=source, text=text)]
