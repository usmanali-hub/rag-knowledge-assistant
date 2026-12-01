import pytest

from rag_assistant.categories import CATEGORIES, category_for


def test_category_for_known_file_without_extension():
    assert category_for("bm25.md") == "retrieval"


def test_category_for_accepts_a_bare_stem_too():
    assert category_for("bm25") == "retrieval"


def test_category_for_raises_for_an_unregistered_filename():
    with pytest.raises(KeyError, match="no category registered"):
        category_for("not-a-real-doc.md")


def test_every_registered_category_is_one_of_the_three_groups():
    assert set(CATEGORIES.values()) <= {"retrieval", "llm", "infra"}
