from rag_assistant.faithfulness import answer_faithfulness, sentence_faithfulness
from rag_assistant.retriever import Hit
from rag_assistant.text import Chunk


def hit(source, text, index=0, score=1.0):
    return Hit(Chunk(source, index, text), score)


def test_sentence_faithfulness_perfect_when_every_word_is_in_the_source():
    assert sentence_faithfulness("cats sleep often", "cats sleep often all day long") == 1.0


def test_sentence_faithfulness_zero_when_nothing_overlaps():
    assert sentence_faithfulness("dogs bark loudly", "cats sleep often") == 0.0


def test_sentence_faithfulness_partial_overlap_is_a_fraction():
    # 3 content words (cats, sleep, mountains), 2 found in the source.
    score = sentence_faithfulness("cats sleep on mountains", "cats sleep often")
    assert 0.0 < score < 1.0


def test_sentence_faithfulness_empty_claim_is_vacuously_faithful():
    # "is", "it", "to" are all dropped as stopwords, leaving no content words to check.
    assert sentence_faithfulness("is it to", "anything at all") == 1.0


def test_answer_faithfulness_scores_a_genuinely_extracted_sentence_as_fully_faithful():
    hits = [hit("a.md", "Cosine similarity needs unit vectors for correct scoring.")]
    report = answer_faithfulness(
        "Cosine similarity needs unit vectors for correct scoring. [a.md#0]", hits
    )
    assert report.mean_score == 1.0
    assert report.checked == 1
    assert report.unchecked == 0
    assert report.fully_faithful is True


def test_answer_faithfulness_catches_a_sentence_that_invents_a_claim():
    hits = [hit("a.md", "Cosine similarity needs unit vectors for correct scoring.")]
    report = answer_faithfulness(
        "Cosine similarity runs twice as fast on a GPU cluster. [a.md#0]", hits
    )
    assert report.mean_score < 0.5
    assert report.fully_faithful is False


def test_answer_faithfulness_leaves_an_uncited_sentence_unchecked_not_unfaithful():
    hits = [hit("a.md", "Cosine similarity needs unit vectors.")]
    report = answer_faithfulness("This sentence has no citation at all.", hits)
    assert report.checked == 0
    assert report.unchecked == 1
    assert report.mean_score == 0.0
    assert report.fully_faithful is False  # nothing checkable, so not affirmatively faithful


def test_answer_faithfulness_leaves_a_citation_to_an_unretrieved_chunk_unchecked():
    hits = [hit("a.md", "Cosine similarity needs unit vectors.")]
    report = answer_faithfulness("Something claimed here. [z.md#9]", hits)
    assert report.checked == 0
    assert report.unchecked == 1


def test_answer_faithfulness_averages_across_multiple_cited_sentences():
    hits = [
        hit("a.md", "Caching reduces repeated computation cost."),
        hit("b.md", "Rate limits cap requests per minute."),
    ]
    answer = (
        "Caching reduces repeated computation cost. [a.md#0] "
        "Rate limits cap requests per minute. [b.md#0]"
    )
    report = answer_faithfulness(answer, hits)
    assert report.checked == 2
    assert report.mean_score == 1.0
