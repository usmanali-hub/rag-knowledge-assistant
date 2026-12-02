"""Keyword, vector and hybrid retrieval over a list of chunks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .categories import category_for
from .embeddings import Embedder, HashingEmbedder
from .loaders import iter_documents
from .text import Chunk, chunk_words
from .vector_store import NumpyVectorStore, VectorStore


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def reciprocal_rank_fusion(
    rankings: list[list[int]], k: int = 60, weights: list[float] | None = None
) -> dict[int, float]:
    """Merge several best-first rankings of item ids.

    Each item scores sum(1 / (k + rank)) over the rankings it appears in. Using ranks instead of
    raw scores means BM25 and cosine scores never have to be put on the same scale. Optional
    ``weights`` (one per ranking) let a stronger ranker count for more.
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + weight / (k + rank)
    return fused


def load_corpus(
    directory: str | Path,
    size: int = 80,
    overlap: int = 20,
    extensions: tuple[str, ...] = (".md",),
    tag_metadata: bool = True,
) -> list[Chunk]:
    """Load, clean and chunk every document under ``directory``.

    Loading (reading the right way per extension) and cleaning (stripping front matter, tags and
    excess whitespace) now happen in :mod:`rag_assistant.loaders`, ahead of chunking - previously
    this function read each file's raw bytes directly, so a document's YAML front matter or HTML
    markup ended up inside retrievable chunks instead of being filtered out first.

    Each chunk is tagged with ``metadata`` (``source_type``, the file's extension, and
    ``category``, from :mod:`rag_assistant.categories`) so ``Retriever.search``'s
    ``metadata_filter`` has something real to filter on. A filename ``categories.py`` doesn't
    recognise (any ad hoc directory, such as a test fixture, rather than this project's own
    corpus) gets ``category: "uncategorized"`` instead of raising - ``category_for`` itself stays
    strict for a caller who wants that, but a general-purpose loader failing on an arbitrary
    directory would make it unusable for anything but this one corpus. Pass ``tag_metadata=False``
    to skip metadata tagging entirely.
    """
    chunks: list[Chunk] = []
    for name, text in iter_documents(directory, extensions):
        document_chunks = chunk_words(text, name, size, overlap)
        if tag_metadata:
            try:
                category = category_for(name)
            except KeyError:
                category = "uncategorized"
            metadata = {
                "source_type": Path(name).suffix.lstrip("."),
                "category": category,
            }
            document_chunks = [replace(c, metadata=metadata) for c in document_chunks]
        chunks.extend(document_chunks)
    return chunks


class Retriever:
    """Keyword, vector and hybrid retrieval over a list of chunks.

    The dense leg of search goes through a :class:`~rag_assistant.vector_store.VectorStore`
    (``NumpyVectorStore`` by default - the same brute-force matrix multiply this class always
    did, now named and swappable) rather than an inline matrix multiply. ``vector_store`` was
    built as a pluggable interface in an earlier pass but never actually wired into ``Retriever``
    - dense and hybrid search still did their own ``self._matrix @ query`` regardless of what
    store existed - so passing ``FaissVectorStore`` or ``ChromaVectorStore`` here had no effect on
    search results, only on the separate benchmark script. This wires it through for real: the
    vector store is built once from the embedded corpus at construction time and both ``dense``
    and ``hybrid`` modes route their ranking through it.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("need at least one chunk")
        self.chunks = chunks
        self.embedder = embedder or HashingEmbedder()
        texts = [c.text for c in chunks]
        self._bm25 = BM25(texts)
        self._matrix = self.embedder.embed(texts)
        self._store = vector_store or NumpyVectorStore()
        self._store.add(self._matrix)

    def _rank(self, scores: np.ndarray) -> list[int]:
        # Stable sort so ties keep document order, which makes results deterministic.
        return list(np.argsort(-scores, kind="stable"))

    def _dense_rank_and_scores(self, query_vector: np.ndarray) -> tuple[list[int], np.ndarray]:
        """Full best-first ranking (every chunk) and a dense per-chunk score array, via the
        configured ``VectorStore`` - requesting all ``len(self.chunks)`` results is what makes
        this a full ranking rather than just a top-k lookup, since hybrid fusion needs every
        chunk's rank, not only the best few.
        """
        pairs = self._store.search(query_vector, k=len(self.chunks))
        scores = np.zeros(len(self.chunks))
        order = []
        for i, s in pairs:
            scores[i] = s
            order.append(i)
        return order, scores

    def search(
        self,
        query: str,
        k: int = 3,
        mode: str = "hybrid",
        keyword_weight: float = 1.0,
        metadata_filter: dict[str, str] | None = None,
    ) -> list[Hit]:
        """Search, optionally restricted to chunks whose metadata matches every key/value pair
        in ``metadata_filter`` (e.g. ``{"category": "retrieval"}``).

        Filtering happens by narrowing the already-ranked order to matching indices, not by
        re-indexing a subset of chunks: BM25's IDF and the embedder's vocabulary are both fit
        once, over the whole corpus, at ``Retriever.__init__`` time, so every query is scored
        against the same full index regardless of filter - only which results are *returned*
        changes. This keeps a filtered search as cheap as an unfiltered one (no new index to
        build per filter) at the cost of still scoring chunks that end up excluded; for a corpus
        large enough for that to matter, filtering before indexing (a separate ``Retriever`` per
        metadata value) would trade a larger index-build cost for a cheaper per-query one.
        """
        keyword = np.array(self._bm25.scores(query))
        if mode == "bm25":
            order, score = self._rank(keyword), keyword
        elif mode == "dense":
            query_vector = self.embedder.embed([query])[0]
            order, score = self._dense_rank_and_scores(query_vector)
        elif mode == "hybrid":
            query_vector = self.embedder.embed([query])[0]
            dense_order, _ = self._dense_rank_and_scores(query_vector)
            fused = reciprocal_rank_fusion(
                [self._rank(keyword), dense_order], weights=[keyword_weight, 1.0]
            )
            score = np.array([fused.get(i, 0.0) for i in range(len(self.chunks))])
            order = self._rank(score)
        else:
            raise ValueError(f"unknown mode: {mode!r}")

        if metadata_filter:
            order = [
                i for i in order if _matches(self.chunks[i].metadata, metadata_filter)
            ]
        return [Hit(self.chunks[i], float(score[i])) for i in order[:k]]


def _matches(metadata: dict[str, str], metadata_filter: dict[str, str]) -> bool:
    return all(metadata.get(key) == value for key, value in metadata_filter.items())
