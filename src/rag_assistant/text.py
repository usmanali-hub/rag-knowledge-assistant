"""Tokenizing and chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "which",
        "who",
        "why",
        "with",
        "do",
        "does",
        "can",
        "i",
        "you",
    }
)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS] if drop_stopwords else tokens


@dataclass(frozen=True)
class Chunk:
    """A slice of a source document that can be retrieved and cited.

    ``metadata`` is an open string-keyed dict (empty by default, so every existing call site that
    builds a ``Chunk`` without it keeps working unchanged) for whatever a loader or caller wants
    to attach and later filter search results by - a document category, its file extension, an
    ingestion date. Chunking functions themselves attach none of it; ``load_corpus`` is where a
    real pipeline tags chunks with metadata drawn from the document they came from. Equality still
    works (``==`` compares dicts fine field by field); nothing here calls ``hash()`` on a ``Chunk``,
    which is the only operation a dict field would actually break.
    """

    source: str
    index: int
    text: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.source}#{self.index}"


def chunk_words(
    text: str, source: str, size: int = 80, overlap: int = 20
) -> list[Chunk]:
    """Split ``text`` into windows of ``size`` words that share ``overlap`` words.

    Overlap keeps sentences that straddle a boundary retrievable from at least one chunk.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start : start + size]
        chunks.append(Chunk(source=source, index=i, text=" ".join(window)))
        if start + size >= len(words):
            break
    return chunks


def chunk_characters(
    text: str, source: str, size: int = 400, overlap: int = 80
) -> list[Chunk]:
    """Split ``text`` into character windows of ``size`` sharing ``overlap`` characters."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    cleaned = text.strip()
    if not cleaned:
        return []
    step = size - overlap
    chunks = []
    idx = 0
    start = 0
    while start < len(cleaned):
        window = cleaned[start : start + size]
        chunks.append(Chunk(source=source, index=idx, text=window))
        idx += 1
        if start + size >= len(cleaned):
            break
        start += step
    return chunks


def chunk_paragraphs(text: str, source: str, max_words: int = 120) -> list[Chunk]:
    """Split text on paragraph boundaries (empty lines), grouping short paragraphs
    together until ``max_words`` is reached.

    If an individual paragraph exceeds ``max_words``, it is split into word windows
    using ``chunk_words``.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    current_paras: list[str] = []
    current_count = 0

    def flush() -> None:
        nonlocal current_paras, current_count
        if current_paras:
            chunks.append(
                Chunk(
                    source=source,
                    index=len(chunks),
                    text="\n\n".join(current_paras),
                )
            )
            current_paras = []
            current_count = 0

    for para in paragraphs:
        para_words = len(para.split())
        if para_words > max_words:
            flush()
            # Split overly long paragraph into word chunks
            sub_chunks = chunk_words(
                para, source=source, size=max_words, overlap=max(1, max_words // 4)
            )
            for sc in sub_chunks:
                chunks.append(Chunk(source=source, index=len(chunks), text=sc.text))
        elif current_count + para_words > max_words:
            flush()
            current_paras.append(para)
            current_count = para_words
        else:
            current_paras.append(para)
            current_count += para_words

    flush()
    return chunks


def chunk_markdown_sections(
    text: str, source: str, max_words: int = 150
) -> list[Chunk]:
    """Split markdown text into semantic sections based on header lines (# to ######),
    preserving header hierarchy as context prefix for retrieved chunks.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    lines = text.strip().splitlines()
    if not lines:
        return []

    sections: list[tuple[str, list[str]]] = []
    current_header = ""
    current_body: list[str] = []

    for line in lines:
        if re.match(r"^#{1,6}\s+", line):
            if current_body or current_header:
                sections.append((current_header, current_body))
                current_body = []
            current_header = line.strip()
        else:
            current_body.append(line)

    if current_body or current_header:
        sections.append((current_header, current_body))

    chunks: list[Chunk] = []
    for header, body_lines in sections:
        body_text = "\n".join(body_lines).strip()
        if not body_text:
            continue
        full_text = f"{header}\n{body_text}".strip() if header else body_text
        words = full_text.split()
        if len(words) <= max_words:
            chunks.append(Chunk(source=source, index=len(chunks), text=full_text))
        else:
            # Sub-chunk while retaining header
            sub_chunks = chunk_words(
                body_text,
                source=source,
                size=max_words - len(header.split()),
                overlap=20,
            )
            for sc in sub_chunks:
                t = f"{header}\n{sc.text}".strip() if header else sc.text
                chunks.append(Chunk(source=source, index=len(chunks), text=t))

    return chunks
