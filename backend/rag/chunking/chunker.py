"""Scientific-document chunking: heading-aware for Markdown, table-preserving,
sentence-boundary packing with overlap for prose."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from rag.ingestion.loaders import Doc

MAX_CHARS = 1400
OVERLAP = 200


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    section: str
    collection: str
    title: str
    source_type: str
    year: int | None
    citation: dict
    redistributable: bool

    def to_dict(self):
        return asdict(self)


def _split_sections(md: str) -> list[tuple[str, str]]:
    parts, current, buf = [], "Overview", []
    for ln in md.splitlines():
        h = re.match(r"^(#{1,3})\s+(.*)", ln)
        if h:
            if "".join(buf).strip():
                parts.append((current, "\n".join(buf)))
            current, buf = h.group(2).strip(), []
        else:
            buf.append(ln)
    if "".join(buf).strip():
        parts.append((current, "\n".join(buf)))
    return parts


def _pack(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    # keep markdown tables intact as single blocks where possible
    blocks = re.split(r"\n(?=\|)|(?<=\|)\n(?!\|)", text)
    units: list[str] = []
    for b in blocks:
        if b.lstrip().startswith("|") or len(b) <= MAX_CHARS:
            units.append(b)
        else:
            units.extend(re.split(r"(?<=[.!?])\s+", b))
    chunks, cur = [], ""
    for u in units:
        if len(cur) + len(u) + 1 > MAX_CHARS and cur:
            chunks.append(cur.strip())
            cur = cur[-OVERLAP:] + " " + u
        else:
            cur += ("\n" if u.lstrip().startswith("|") else " ") + u
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def chunk_doc(doc: Doc) -> list[Chunk]:
    out = []
    if doc.doc_id.startswith(("kb:", "model:")):
        sections = _split_sections(doc.text)
    else:
        sections = [("", doc.text)]
    n = 0
    for sec, body in sections:
        for piece in _pack(body.strip()):
            if len(piece) < 40:
                continue
            prefix = f"{doc.title}" + (f" — {sec}" if sec else "")
            out.append(Chunk(chunk_id=f"{doc.doc_id}::{n}", doc_id=doc.doc_id, text=f"{prefix}\n{piece}", section=sec,
                             collection=doc.collection, title=doc.title, source_type=doc.source_type, year=doc.year,
                             citation=doc.citation, redistributable=doc.redistributable))
            n += 1
    return out
