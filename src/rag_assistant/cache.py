"""Caching an ``Answerer`` to control repeated-question cost.

``ExtractiveAnswerer`` is free - it just scans already-retrieved text. ``LLMAnswerer`` is not: each
call is a real request to a paid API, billed whether or not the question has been asked before. A
knowledge assistant fielding the same handful of common questions repeatedly (as any FAQ-style
deployment does) pays for the same completion over and over unless something short-circuits the
repeat. ``CachedAnswerer`` is that short-circuit: it wraps any ``Answerer`` and skips the call
entirely when the same question was already answered from the same retrieved context.

The cache key is the question text plus the retrieved chunk ids, not the question alone, because
the answer depends on both - the same question asked with a different ``mode``/``k``/retrieval
strategy can retrieve different hits and deserves a different cache entry, while the same question
retrieving the exact same hits (the common case for a repeat) is a safe hit. This also means a
corpus update that changes which chunks get retrieved naturally invalidates stale entries instead
of needing an explicit invalidation step.

Eviction is plain least-recently-used, via ``OrderedDict.move_to_end`` on every hit, bounded by
``maxsize``. There's no time-based expiry: this is an in-process, in-memory cache for one running
process, not a persistent store, so "stale forever" isn't a real failure mode here - the process
restarting (e.g. after a corpus change at deploy) clears it.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from .retriever import Hit


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0

    def estimated_savings(self, cost_per_call: float) -> float:
        """Dollar cost avoided by not re-running the wrapped answerer on a cache hit."""
        return self.hits * cost_per_call


def _cache_key(question: str, hits: list[Hit]) -> tuple[str, tuple[str, ...]]:
    return question, tuple(h.chunk.id for h in hits)


@dataclass
class CachedAnswerer:
    """Wraps any ``Answerer``-shaped object (anything with an ``answer(question, hits)`` method,
    including another ``CachedAnswerer``) with an LRU cache keyed on (question, retrieved chunk
    ids). Use it around an ``LLMAnswerer`` to avoid paying for a completion the cache already has;
    wrapping ``ExtractiveAnswerer`` is harmless but saves nothing, since there's no real cost to cut.
    """

    answerer: object
    maxsize: int = 256
    _cache: OrderedDict[tuple[str, tuple[str, ...]], str] = field(default_factory=OrderedDict, init=False)
    stats: CacheStats = field(default_factory=CacheStats, init=False)

    def answer(self, question: str, hits: list[Hit]) -> str:
        key = _cache_key(question, hits)
        if key in self._cache:
            self.stats.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self.stats.misses += 1
        text: str = self.answerer.answer(question, hits)  # type: ignore[attr-defined]
        self._cache[key] = text
        self._cache.move_to_end(key)
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return text

    def clear(self) -> None:
        self._cache.clear()
        self.stats = CacheStats()
