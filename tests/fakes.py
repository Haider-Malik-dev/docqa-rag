from __future__ import annotations

import json
import zipfile
import zlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from docqa.index import tokenize


def fake_reply(
    payload: dict[str, Any] | str,
    stop_reason: str = "end_turn",
    stop_details: Any = None,
) -> SimpleNamespace:
    """A stand-in for a BetaMessage: a thinking block followed by the JSON text."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(
        model="claude-opus-5-5",
        stop_reason=stop_reason,
        stop_details=stop_details,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


class FakeAnthropic:
    """Records the kwargs of each beta.messages.create call and returns canned replies."""

    def __init__(self, *replies: SimpleNamespace, error: Exception | None = None):
        self.calls: list[dict[str, Any]] = []
        self._replies = list(replies)
        self._error = error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._replies.pop(0)


class HashingEmbedder:
    """Bag-of-words vectors from a stable hash: deterministic, no model download.

    Texts that share words get similar vectors, which is enough for retrieval
    tests to be meaningful.
    """

    model_name = "test/hashing"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in tokenize(text):
            vector[zlib.crc32(token.encode()) % self.dim] += 1.0
        return vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._embed(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


class OverlapReranker:
    """Scores a passage by the share of query terms it contains; records each call."""

    model_name = "test/overlap"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        terms = set(tokenize(query))
        return [len(terms & set(tokenize(t))) / max(len(terms), 1) for t in texts]


def write_docx(path: Path, body: str, main_part: str = "word/document.xml") -> None:
    """Write a Word document holding `body`, which is WordprocessingML."""
    links = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        f'relationships/officeDocument" Target="{main_part}"/></Relationships>'
    )
    document = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("_rels/.rels", links)
        archive.writestr(main_part, document)


def write_pdf(path: Path, page_texts: list[str], exclamation_mark: str | None = None) -> None:
    """Write a minimal valid PDF with one line of Helvetica text per page.

    `exclamation_mark` is the UTF-16 code, in hex, that the font's ToUnicode table gives
    for "!". Real PDFs use such tables for symbols and ligatures.
    """
    first_page_id = 4
    page_ids = [first_page_id + 2 * i for i in range(len(page_texts))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    if exclamation_mark:
        table_id = first_page_id + 2 * len(page_texts)
        objects[2] = objects[2].replace(b" >>", f" /ToUnicode {table_id} 0 R >>".encode())
    for page_id, text in zip(page_ids, page_texts, strict=True):
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>"
            ).encode()
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    if exclamation_mark:
        table = (
            "begincmap\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
            f"1 beginbfchar\n<21> <{exclamation_mark}>\nendbfchar\nendcmap"
        ).encode()
        objects.append(f"<< /Length {len(table)} >>\nstream\n".encode() + table + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(out))
