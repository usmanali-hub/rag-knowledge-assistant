from rag_assistant.generate import (
    GROUNDED_PROMPT,
    PROMPT,
    Citation,
    answer_with_citations,
    build_grounded_prompt,
    build_prompt,
    extract_citations,
)
from rag_assistant.retriever import Hit
from rag_assistant.text import Chunk


def hit(source, index=0, text="text", score=1.0):
    return Hit(Chunk(source, index, text), score)


def test_extract_citations_finds_every_marker_in_order():
    hits = [hit("a.md", 0), hit("b.md", 2)]
    answer = "Cats sleep. [a.md#0] Dogs bark. [b.md#2]"
    citations = extract_citations(answer, hits)
    assert [c.chunk_id for c in citations] == ["a.md#0", "b.md#2"]
    assert all(c.grounded for c in citations)


def test_extract_citations_flags_a_citation_not_in_the_retrieved_hits():
    hits = [hit("a.md", 0)]
    citations = extract_citations("Something. [made-up.md#9]", hits)
    assert citations == [Citation("made-up.md#9", grounded=False)]


def test_extract_citations_returns_empty_list_for_an_uncited_answer():
    assert extract_citations("No brackets here at all.", [hit("a.md")]) == []


def test_citation_source_strips_the_chunk_index():
    assert Citation("docs/a.md#3", grounded=True).source == "docs/a.md"


def test_cited_answer_fully_grounded_requires_at_least_one_citation():
    hits = [hit("a.md", 0)]
    cited = answer_with_citations("q", hits, _Scripted("An answer with no citation at all."))
    assert cited.citations == []
    assert cited.fully_grounded is False


def test_cited_answer_fully_grounded_true_when_every_citation_matches():
    hits = [hit("a.md", 0), hit("b.md", 1)]
    cited = answer_with_citations("q", hits, _Scripted("Fact one. [a.md#0] Fact two. [b.md#1]"))
    assert cited.fully_grounded is True
    assert cited.hallucinated == []


def test_cited_answer_not_grounded_when_any_citation_is_hallucinated():
    hits = [hit("a.md", 0)]
    cited = answer_with_citations("q", hits, _Scripted("Fact. [a.md#0] Fabricated. [z.md#9]"))
    assert cited.fully_grounded is False
    assert [c.chunk_id for c in cited.hallucinated] == ["z.md#9"]


def test_cited_answer_not_grounded_when_there_were_no_hits_at_all():
    cited = answer_with_citations("q", [], _Scripted("I don't know: nothing relevant was retrieved."))
    assert cited.had_hits is False
    assert cited.fully_grounded is False


def test_build_grounded_prompt_uses_the_stricter_template():
    hits = [hit("a.md", 0, "X is a thing.")]
    grounded = build_grounded_prompt("What is X?", hits)
    loose = build_prompt("What is X?", hits)
    assert grounded != loose
    assert "[a.md#0] X is a thing." in grounded
    assert "every sentence" in GROUNDED_PROMPT.lower()
    assert "every sentence" not in PROMPT.lower()


class _Scripted:
    def __init__(self, text: str) -> None:
        self._text = text

    def answer(self, question, hits):
        return self._text
