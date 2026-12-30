"""Text of a Word document. A .docx file is a zip of XML files, so the standard library will do."""

from __future__ import annotations

import posixpath
import zipfile
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree

# Real documents keep their pictures in separate files, so the XML with the text is small.
MAX_XML_BYTES = 100_000_000

# Text that was deleted or moved away with tracked changes, the older copy of a text box,
# and formatting, which has its own "tab" elements.
_SKIPPED = {"del", "moveFrom", "Fallback", "pPr", "rPr"}
_CHARACTERS = {"tab": "\t", "br": "\n", "cr": "\n", "noBreakHyphen": "-"}


def read_docx(path: Path) -> str:
    """Paragraphs and tables in reading order, one row per line with cells between bars."""
    with zipfile.ZipFile(path) as archive:
        document = _parse(archive, _main_part(archive))
    return "\n\n".join(block for block in _blocks(document) if block.strip())


def _parse(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    if archive.getinfo(name).file_size > MAX_XML_BYTES:
        raise ValueError(f"{name} is larger than {MAX_XML_BYTES:,} bytes")
    return ElementTree.fromstring(archive.read(name))


def _main_part(archive: zipfile.ZipFile) -> str:
    # Nearly always word/document.xml, but only this file says so for certain.
    for link in _parse(archive, "_rels/.rels"):
        if link.get("Type", "").endswith("/officeDocument"):
            return posixpath.normpath(link.get("Target", "")).lstrip("/")
    raise ValueError("no document in it")


def _name(element: ElementTree.Element) -> str:
    # Without the namespace: Word has two for the same elements ("strict" and the usual one).
    return element.tag.rpartition("}")[2]


def _blocks(parent: ElementTree.Element) -> Iterator[str]:
    for child in parent:
        name = _name(child)
        if name == "p":
            yield _text(child)
        elif name == "tbl":
            yield "\n".join(_rows(child))
        elif name not in _SKIPPED:
            # A content control or another wrapper around paragraphs and tables.
            yield from _blocks(child)


def _rows(table: ElementTree.Element) -> Iterator[str]:
    for row in _inside(table, "tr"):
        cells = [" ".join(" ".join(_blocks(cell)).split()) for cell in _inside(row, "tc")]
        if any(cells):
            yield " | ".join(cells)


def _inside(parent: ElementTree.Element, name: str) -> Iterator[ElementTree.Element]:
    """Rows of a table or cells of a row, but not those of a table inside a cell."""
    for child in parent:
        if _name(child) == name:
            yield child
        elif _name(child) not in _SKIPPED:
            yield from _inside(child, name)


def _text(element: ElementTree.Element) -> str:
    parts: list[str] = []
    for child in element:
        name = _name(child)
        if name == "t":
            parts.append(child.text or "")
        elif name in _CHARACTERS:
            parts.append(_CHARACTERS[name])
        elif name == "txbxContent":
            parts.append("\n" + "\n".join(_blocks(child)) + "\n")
        elif name not in _SKIPPED:
            parts.append(_text(child))
    return "".join(parts)
