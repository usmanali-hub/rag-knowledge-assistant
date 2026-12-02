from rag_assistant.refusal import (
    DEFAULT_MIN_SCORE,
    I_DONT_KNOW,
    guarded_answer,
    should_answer,
)
from rag_assistant.retriever import Hit
from rag_assistant.text import Chunk


def hit(score, source="a.md", index=0, text="text"):
    return Hit(Chunk(source, index, text), score)


def test_should_answer_true_when_top_score_clears_the_threshold():
    assert should_answer([hit(0.9), hit(0.2)]) is True


def test_should_answer_false_when_top_score_is_below_the_threshold():
    assert should_answer([hit(0.1)]) is False


def test_should_answer_false_for_an_empty_hit_list():
    assert should_answer([]) is False


def test_should_answer_respects_a_custom_threshold():
    assert should_answer([hit(0.5)], min_score=0.6) is False
    assert should_answer([hit(0.5)], min_score=0.4) is True


def test_should_answer_boundary_is_inclusive():
    assert should_answer([hit(DEFAULT_MIN_SCORE)]) is True


class _Scripted:
    def __init__(self, text: str) -> None:
        self._text = text

    def answer(self, question, hits):
        return self._text


def test_guarded_answer_refuses_without_calling_the_answerer_on_a_weak_match():
    def boom(question, hits):
        raise AssertionError("answerer should not be called on a weak match")

    class Boom:
        answer = staticmethod(boom)

    weak_dense = [hit(0.05)]
    result = guarded_answer("some question", weak_dense, weak_dense, Boom())
    assert result.text == I_DONT_KNOW
    assert result.citations == []


def test_guarded_answer_calls_the_answerer_on_a_strong_match():
    strong = [hit(0.9, source="a.md", index=0)]
    answerer = _Scripted("The answer is here. [a.md#0]")
    result = guarded_answer("some question", strong, strong, answerer)
    assert result.text == "The answer is here. [a.md#0]"
    assert result.fully_grounded is True


def test_guarded_answer_gates_on_dense_hits_even_when_answering_from_a_different_mode():
    # The hits used to build the answer can come from hybrid/bm25 search; the gate always looks
    # at the separate dense_hits passed in, regardless of what the answer itself is built from.
    answer_hits = [hit(1000.0, source="a.md", index=0)]  # a big raw BM25-style score
    weak_dense = [hit(0.05, source="a.md", index=0)]
    result = guarded_answer("q", answer_hits, weak_dense, _Scripted("should not appear"))
    assert result.text == I_DONT_KNOW
