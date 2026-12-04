import pytest

from rag_assistant.evaluate import Case, hit_rate_sweep
from rag_assistant.retriever import Hit
from rag_assistant.text import Chunk


def hit(source, index=0, score=1.0):
    return Hit(Chunk(source, index, "text"), score)


def make_search(order: list[str]):
    """A fake search that always returns the given sources, best-first, regardless of query."""

    def search(question: str, k: int) -> list[Hit]:
        return [hit(s) for s in order][:k]

    return search


def test_hit_rate_sweep_improves_or_stays_flat_as_k_grows():
    cases: list[Case] = [{"question": "q", "sources": ["c.md"]}]
    search = make_search(["a.md", "b.md", "c.md", "d.md"])
    rates = hit_rate_sweep(search, cases, ks=(1, 2, 3, 4))
    assert rates[1] == 0.0
    assert rates[2] == 0.0
    assert rates[3] == 1.0
    assert rates[4] == 1.0


def test_hit_rate_sweep_at_k_one_matches_a_top_hit():
    cases: list[Case] = [{"question": "q", "sources": ["a.md"]}]
    search = make_search(["a.md", "b.md"])
    assert hit_rate_sweep(search, cases, ks=(1,))[1] == 1.0


def test_hit_rate_sweep_averages_across_several_cases():
    search = make_search(["a.md", "b.md", "c.md"])
    cases: list[Case] = [
        {"question": "q1", "sources": ["a.md"]},  # hit at k=1
        {"question": "q2", "sources": ["z.md"]},  # never hits
    ]
    rates = hit_rate_sweep(search, cases, ks=(1, 3))
    assert rates[1] == 0.5
    assert rates[3] == 0.5


def test_hit_rate_sweep_rejects_an_empty_ks_tuple():
    with pytest.raises(ValueError):
        hit_rate_sweep(make_search(["a.md"]), [{"question": "q", "sources": ["a.md"]}], ks=())
