"""Corpus-agnostic document loaders and chunking for the RAG pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from rag.models import Chunk


def chunk_text(
    text: str,
    doc_id: str,
    source: str,
    chunk_size_words: int = 300,
    overlap_words: int = 50,
    acl_tags: tuple[str, ...] = (),
    metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """Split text into overlapping word-window Chunks."""
    words = text.split()
    if not words:
        return []

    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be >= 0 and < chunk_size_words")

    step = chunk_size_words - overlap_words
    base_meta = dict(metadata) if metadata else {}
    chunks: list[Chunk] = []

    for idx, start in enumerate(range(0, len(words), step)):
        window = words[start : start + chunk_size_words]
        chunk_body = " ".join(window)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::chunk_{idx}",
                doc_id=doc_id,
                text=chunk_body,
                source=source,
                acl_tags=acl_tags,
                metadata={**base_meta, "chunk_index": idx},
            )
        )
        if start + chunk_size_words >= len(words):
            break

    return chunks


def load_jsonl(
    path: Path,
    chunk_size_words: int = 300,
    overlap_words: int = 50,
) -> list[Chunk]:
    """Load BEIR-style or generic JSONL documents into Chunks."""
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            doc_id = str(row.get("_id") or row.get("doc_id") or row.get("id") or f"{path.stem}_{line_num}")
            title = str(row.get("title") or "").strip()
            body = str(row.get("text") or "").strip()
            full_text = f"{title}\n{body}".strip() if title else body
            source = str(row.get("source") or path)
            raw_acls = row.get("acl_tags") or ()
            acl_tags = tuple(str(t) for t in raw_acls)
            meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            chunks.extend(
                chunk_text(
                    text=full_text,
                    doc_id=doc_id,
                    source=source,
                    chunk_size_words=chunk_size_words,
                    overlap_words=overlap_words,
                    acl_tags=acl_tags,
                    metadata=meta,
                )
            )
    return chunks


def _read_plain_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read_pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(p.strip() for p in pages if p.strip())


def _read_docx_text(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            seen_tc: set[int] = set()
            cells: list[str] = []
            for cell in row.cells:
                tc_id = id(cell._tc)
                if tc_id in seen_tc:
                    continue
                seen_tc.add(tc_id)
                txt = cell.text.strip()
                if txt:
                    cells.append(txt)
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


_TEXT_EXTRACTORS: dict[str, Callable[[Path], str]] = {
    ".txt": _read_plain_text,
    ".md": _read_plain_text,
    ".pdf": _read_pdf_text,
    ".docx": _read_docx_text,
}


def _load_single_file(
    file_path: Path,
    doc_id: str,
    chunk_size_words: int,
    overlap_words: int,
) -> list[Chunk]:
    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        return load_jsonl(file_path, chunk_size_words, overlap_words)
    extractor = _TEXT_EXTRACTORS.get(suffix)
    if extractor is None:
        return []
    try:
        text = extractor(file_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to extract text from {file_path}: {exc}") from exc
    return chunk_text(
        text=text,
        doc_id=doc_id,
        source=str(file_path),
        chunk_size_words=chunk_size_words,
        overlap_words=overlap_words,
    )


def load_directory(
    path: Path,
    chunk_size_words: int = 300,
    overlap_words: int = 50,
) -> list[Chunk]:
    """Load a single file or recursively load .txt, .md, .pdf, .docx, and .jsonl files."""
    if not path.exists():
        raise FileNotFoundError(f"Data path does not exist: {path}")

    if path.is_file():
        return _load_single_file(path, path.name, chunk_size_words, overlap_words)

    chunks: list[Chunk] = []
    for file_path in sorted(path.rglob("*")):
        if not file_path.is_file():
            continue
        rel_id = str(file_path.relative_to(path)).replace("\\", "/")
        chunks.extend(
            _load_single_file(file_path, rel_id, chunk_size_words, overlap_words)
        )
    return chunks
