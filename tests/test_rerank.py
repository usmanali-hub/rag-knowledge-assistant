from rag_assistant.rerank import OverlapReranker, rerank
from rag_assistant.retriever import Hit
from rag_assistant.text import Chunk


def hit(source, text, score=1.0, index=0):
    return Hit(Chunk(source, index, text), score)


def test_overlap_reranker_rewards_a_bigram_phrase_match_over_scattered_words():
    reranker = OverlapReranker()
    # "vector database" as an exact phrase vs. the same two content words in reversed order -
    # tokenize() drops stopwords, so this has to differ in the content words' own order, not just
    # in which stopwords separate them (those get removed before bigrams are even built).
    phrase_match = reranker.score("vector database search", "a vector database handles search")
    scattered = reranker.score("vector database search", "search needs a database for vectors")
    assert phrase_match > scattered


def test_overlap_reranker_rewards_covering_more_distinct_query_terms():
    reranker = OverlapReranker()
    covers_all = reranker.score("cats dogs birds", "cats and dogs and birds all live here")
    covers_one_repeated = reranker.score("cats dogs birds", "cats cats cats cats cats")
    assert covers_all > covers_one_repeated


def test_overlap_reranker_handles_an_empty_query():
    assert OverlapReranker().score("", "some text") == 0.0


def test_rerank_reorders_hits_by_the_new_score():
    hits = [
        hit("weak.md", "irrelevant content about something else entirely", score=0.9),
        hit("strong.md", "vector databases store embeddings for fast search", score=0.1),
    ]
    result = rerank("vector databases embeddings", hits, OverlapReranker())
    assert [h.chunk.source for h in result] == ["strong.md", "weak.md"]
    # Scores are replaced with the reranker's own scale, not the original retrieval scores.
    assert result[0].score > result[1].score


def test_rerank_preserves_every_input_hit():
    hits = [hit(f"{i}.md", f"doc number {i}") for i in range(5)]
    result = rerank("doc", hits, OverlapReranker())
    assert {h.chunk.source for h in result} == {h.chunk.source for h in hits}


def test_rerank_top_n_only_scores_a_limited_candidate_prefix():
    hits = [
        hit("a.md", "no match here"),
        hit("b.md", "no match here either"),
        hit("c.md", "needle phrase appears here"),
    ]
    # top_n=2 means "needle phrase" (at index 2) never even gets considered.
    result = rerank("needle phrase", hits, OverlapReranker(), top_n=2)
    assert len(result) == 2
    assert {h.chunk.source for h in result} == {"a.md", "b.md"}
