import pytest

from rag_assistant.text import (
    chunk_characters,
    chunk_markdown_sections,
    chunk_paragraphs,
    chunk_words,
    tokenize,
)


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Quick, brown FOX!") == ["quick", "brown", "fox"]
    assert tokenize("The cat", drop_stopwords=False) == ["the", "cat"]


def test_chunk_words_overlap_and_coverage():
    text = " ".join(str(i) for i in range(25))
    chunks = chunk_words(text, "doc.md", size=10, overlap=3)
    assert [c.index for c in chunks] == [0, 1, 2, 3]
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]
    assert chunks[-1].text.split()[-1] == "24"  # nothing dropped at the end


def test_chunk_words_short_and_empty():
    assert len(chunk_words("a b c", "d.md", size=10, overlap=2)) == 1
    assert chunk_words("   ", "d.md") == []


def test_chunk_ids_include_source():
    assert chunk_words("a b", "x.md")[0].id == "x.md#0"


@pytest.mark.parametrize("size,overlap", [(0, 0), (5, 5), (5, -1)])
def test_chunk_words_validates_arguments(size, overlap):
    with pytest.raises(ValueError):
        chunk_words("a b c", "d.md", size=size, overlap=overlap)


def test_chunk_characters_splits_with_overlap():
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = chunk_characters(text, "alpha.txt", size=10, overlap=2)
    assert len(chunks) == 3
    assert chunks[0].text == "abcdefghij"
    assert chunks[1].text == "ijklmnopqr"
    assert chunks[2].text == "qrstuvwxyz"
    assert chunks[0].id == "alpha.txt#0"


def test_chunk_characters_validation():
    with pytest.raises(ValueError):
        chunk_characters("hello", "t.txt", size=0)
    with pytest.raises(ValueError):
        chunk_characters("hello", "t.txt", size=5, overlap=5)
    assert chunk_characters("   ", "t.txt") == []


def test_chunk_paragraphs_groups_short_paragraphs():
    p1 = "First paragraph with five words."
    p2 = "Second short paragraph here."
    p3 = "Third paragraph completes the group."
    text = f"{p1}\n\n{p2}\n\n{p3}"
    chunks = chunk_paragraphs(text, "doc.md", max_words=30)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_chunk_paragraphs_splits_oversized_paragraph():
    long_para = " ".join([f"word{i}" for i in range(50)])
    chunks = chunk_paragraphs(long_para, "doc.md", max_words=20)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 20


def test_chunk_markdown_sections_preserves_headers():
    doc = (
        "# Title\nIntroductory text.\n\n"
        "## Section A\nDetails about feature A.\n\n"
        "## Section B\nDetails about feature B."
    )
    chunks = chunk_markdown_sections(doc, "guide.md", max_words=50)
    assert len(chunks) == 3
    assert "Title" in chunks[0].text
    assert "## Section A" in chunks[1].text
    assert "## Section B" in chunks[2].text

