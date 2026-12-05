from rag_assistant.cache import CachedAnswerer
from rag_assistant.retriever import Hit
from rag_assistant.text import Chunk


def _hit(idx: int, text: str = "some text") -> Hit:
    return Hit(Chunk(source="doc.md", index=idx, text=text), score=1.0)


class _CountingAnswerer:
    def __init__(self, reply: str = "an answer") -> None:
        self.reply = reply
        self.calls = 0

    def answer(self, question: str, hits: list[Hit]) -> str:
        self.calls += 1
        return self.reply


def test_repeat_question_with_same_hits_is_a_cache_hit_and_skips_the_wrapped_call():
    inner = _CountingAnswerer()
    cached = CachedAnswerer(inner)
    hits = [_hit(0)]

    first = cached.answer("what is a chunk?", hits)
    second = cached.answer("what is a chunk?", hits)

    assert first == second == "an answer"
    assert inner.calls == 1
    assert cached.stats.hits == 1 and cached.stats.misses == 1


def test_same_question_with_different_hits_is_not_a_cache_hit():
    inner = _CountingAnswerer()
    cached = CachedAnswerer(inner)

    cached.answer("what is a chunk?", [_hit(0)])
    cached.answer("what is a chunk?", [_hit(1)])

    assert inner.calls == 2
    assert cached.stats.hits == 0 and cached.stats.misses == 2


def test_different_question_same_hits_is_not_a_cache_hit():
    inner = _CountingAnswerer()
    cached = CachedAnswerer(inner)
    hits = [_hit(0)]

    cached.answer("what is a chunk?", hits)
    cached.answer("what is a vector?", hits)

    assert inner.calls == 2


def test_lru_eviction_drops_the_least_recently_used_entry_once_over_maxsize():
    inner = _CountingAnswerer()
    cached = CachedAnswerer(inner, maxsize=2)

    cached.answer("q1", [_hit(0)])
    cached.answer("q2", [_hit(1)])
    cached.answer("q3", [_hit(2)])  # evicts q1, since q2 was touched more recently than q1

    assert inner.calls == 3
    cached.answer("q1", [_hit(0)])  # q1 was evicted: this is a fresh call, not a cache hit
    assert inner.calls == 4
    cached.answer("q3", [_hit(2)])  # q3 is still cached
    assert inner.calls == 4


def test_accessing_an_entry_protects_it_from_eviction_lru_order():
    inner = _CountingAnswerer()
    cached = CachedAnswerer(inner, maxsize=2)

    cached.answer("q1", [_hit(0)])
    cached.answer("q2", [_hit(1)])
    cached.answer("q1", [_hit(0)])  # touch q1 again, making q2 the least-recently-used
    cached.answer("q3", [_hit(2)])  # evicts q2, not q1

    assert inner.calls == 3
    cached.answer("q1", [_hit(0)])  # still cached
    assert inner.calls == 3
    cached.answer("q2", [_hit(1)])  # was evicted
    assert inner.calls == 4


def test_clear_resets_both_the_cache_and_the_stats():
    inner = _CountingAnswerer()
    cached = CachedAnswerer(inner)
    cached.answer("q1", [_hit(0)])
    cached.answer("q1", [_hit(0)])
    assert cached.stats.hits == 1

    cached.clear()
    assert cached.stats.hits == 0 and cached.stats.misses == 0
    cached.answer("q1", [_hit(0)])
    assert inner.calls == 2  # the old entry is gone, so this is a fresh call


def test_hit_rate_and_estimated_savings():
    inner = _CountingAnswerer()
    cached = CachedAnswerer(inner)
    hits = [_hit(0)]
    for _ in range(4):
        cached.answer("q1", hits)  # 1 miss, 3 hits

    assert cached.stats.hit_rate == 0.75
    assert round(cached.stats.estimated_savings(0.01), 4) == 0.03


def test_empty_stats_hit_rate_is_zero_not_a_division_error():
    inner = _CountingAnswerer()
    cached = CachedAnswerer(inner)
    assert cached.stats.hit_rate == 0.0
    assert cached.stats.estimated_savings(0.01) == 0.0
