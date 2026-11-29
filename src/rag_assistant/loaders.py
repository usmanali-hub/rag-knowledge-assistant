"""Loading and cleaning source documents before they are chunked.

``load_corpus`` in :mod:`rag_assistant.retriever` used to read each ``.md`` file's raw bytes
straight into ``chunk_words`` with no cleaning step at all. That is fine for this repo's own
hand-written corpus, but it is not what "loading a document" means in general: real markdown
files often carry YAML front matter that is metadata, not content, and a corpus is not always
all-markdown. This module gives the retriever a small, explicit loading stage: pick a file
reader by extension, strip anything that is not prose, and normalise whitespace, all before a
single word of the result is chunked.
"""

from __future__ import annotations

import re
from pathlib import Path

_FRONTMATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_HTML_TAG = re.compile(r"<[^>]+>")
_BLANK_RUN = re.compile(r"\n{3,}")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")


def strip_frontmatter(text: str) -> str:
    """Drop a leading YAML front matter block (between a pair of ``---`` lines), if present.

    Front matter is metadata about a document (title, tags, dates), not something a reader
    asked a question about, so it should never end up inside a retrievable chunk or be used to
    answer a question it does not actually address.
    """
    return _FRONTMATTER.sub("", text, count=1)


def strip_html_tags(text: str) -> str:
    """Remove HTML/XML-style tags, keeping the text between them.

    A naive corpus loader that chunks raw HTML ends up with chunks that are mostly markup, which
    both wastes retrieval budget on tokens no question will ever match and pads the embedder's
    vocabulary with angle-bracket noise. This does not attempt to parse HTML correctly (an
    unescaped ``<`` inside a code sample would be mangled); it is a best-effort text extractor,
    good enough for the lightly-tagged notes this corpus is built from.
    """
    return _HTML_TAG.sub(" ", text)


def normalize_whitespace(text: str) -> str:
    """Collapse long runs of blank lines and trailing line-whitespace.

    Chunking splits on whitespace-separated words, so excess blank lines do not change the
    tokens a chunk contains - but they do waste "words" of the chunk window on nothing, making a
    chunk's token budget (``size`` in :func:`rag_assistant.text.chunk_words`) cover less real
    content than it looks like it does.
    """
    text = _TRAILING_SPACE.sub("\n", text)
    return _BLANK_RUN.sub("\n\n", text)


def clean_document(text: str) -> str:
    """The standard cleaning pipeline applied to every loaded document, in a fixed order.

    Front matter is stripped first since it is often itself wrapped in a line that could be
    mistaken for other markup; HTML tags second; whitespace normalised last, since both earlier
    steps can themselves introduce blank lines where a tag or a front-matter block used to be.
    """
    return normalize_whitespace(strip_html_tags(strip_frontmatter(text)))


# Extensions this loader knows how to read as plain text. Both read identically today (there is
# no markdown-specific parsing beyond ``clean_document``'s front-matter and tag stripping), but
# keeping them as separate, named loaders documents the intent and gives each format its own
# place to grow a format-specific rule later, without disturbing the other.
def load_markdown(path: Path) -> str:
    return clean_document(path.read_text(encoding="utf-8"))


def load_text(path: Path) -> str:
    return clean_document(path.read_text(encoding="utf-8"))


_LOADERS = {".md": load_markdown, ".txt": load_text}


def load_document(path: Path) -> str:
    """Load and clean a single document by its extension.

    Raises ``ValueError`` for an extension with no registered loader, rather than silently
    falling back to a generic text read - an unsupported format silently included in a corpus
    with no cleaning applied is a worse failure mode than a loud one at ingest time.
    """
    try:
        loader = _LOADERS[path.suffix.lower()]
    except KeyError:
        supported = ", ".join(sorted(_LOADERS))
        raise ValueError(
            f"no loader registered for {path.suffix!r} ({path}); supported: {supported}"
        ) from None
    return loader(path)


def iter_documents(
    directory: str | Path, extensions: tuple[str, ...] = (".md",)
) -> list[tuple[str, str]]:
    """Load every file under ``directory`` matching ``extensions``, as ``(filename, cleaned text)`` pairs.

    Sorted by filename so a corpus's chunk ids are stable across runs and across machines,
    matching the ordering ``load_corpus`` already relied on.
    """
    paths = sorted(p for ext in extensions for p in Path(directory).glob(f"*{ext}"))
    return [(p.name, load_document(p)) for p in paths]
