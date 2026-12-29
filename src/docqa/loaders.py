from __future__ import annotations

import logging
from pathlib import Path

from pypdf import PdfReader

from docqa.models import Page

log = logging.getLogger(__name__)

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}


def load_directory(root: Path) -> list[Page]:
    """Load every supported file under `root`, recursively.

    Sources are stored relative to `root` with forward slashes so an index
    built on Windows still reads sensibly on Linux and vice versa.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")

    pages: list[Page] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        source = path.relative_to(root).as_posix()
        pages.extend(load_file(path, source))
    return pages


def load_file(path: Path, source: str | None = None) -> list[Page]:
    source = source or path.name
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path, source)
    if suffix in TEXT_SUFFIXES:
        text = path.read_text(encoding="utf-8", errors="replace")
        return [Page(source=source, text=text)] if text.strip() else []
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _load_pdf(path: Path, source: str) -> list[Page]:
    # One broken PDF shouldn't abort a whole ingest run, so log and move on. The net is
    # wide on purpose: besides PdfReadError, pypdf raises TypeError or AssertionError on
    # some damaged files, and DependencyError on AES-encrypted ones.
    try:
        reader = PdfReader(path)
        texts = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        log.warning("Skipping %s: %s: %s", path, type(exc).__name__, exc)
        return []

    return [
        Page(source=source, page=number, text=text)
        for number, text in enumerate(texts, start=1)
        if text.strip()
    ]
