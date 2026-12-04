from rag_assistant.query_rewrite import decompose, expand_abbreviations, rewrite_queries


def test_expand_abbreviations_spells_out_a_known_abbreviation():
    assert expand_abbreviations("what is rag") == "what is retrieval augmented generation"


def test_expand_abbreviations_abbreviates_a_known_full_term():
    assert expand_abbreviations("what is a large language model") == "what is a llm"


def test_expand_abbreviations_returns_none_when_nothing_matches():
    assert expand_abbreviations("how does caching reduce cost") is None


def test_expand_abbreviations_handles_several_abbreviations_in_one_query():
    # Note: expansion only replaces the abbreviation tokens themselves - it doesn't fix up
    # surrounding grammar ("an" before a vowel-sounding word), so "an llm" becomes
    # "an large language model", not "a large language model".
    assert expand_abbreviations("rag with an llm") == "retrieval augmented generation with an large language model"


def test_decompose_splits_on_and():
    assert decompose("explain caching and rate limits") == ["explain caching", "rate limits"]


def test_decompose_splits_on_vs_and_versus():
    assert decompose("FAISS vs Chroma") == ["FAISS", "Chroma"]
    assert decompose("FAISS versus Chroma") == ["FAISS", "Chroma"]


def test_decompose_returns_empty_list_for_a_single_question():
    assert decompose("why normalise vectors to unit length") == []


def test_rewrite_queries_always_includes_the_original_first():
    variants = rewrite_queries("how does caching reduce cost")
    assert variants[0] == "how does caching reduce cost"


def test_rewrite_queries_deduplicates_variants():
    # "rag" expands to a phrase that itself contains no further abbreviation or connective, so
    # exactly two variants (original + expansion) should come back, not a repeat of either.
    variants = rewrite_queries("what is rag")
    assert len(variants) == len({v.lower() for v in variants})


def test_rewrite_queries_combines_expansion_and_decomposition():
    variants = rewrite_queries("what is rag and how does ci work")
    assert "what is rag and how does ci work" in variants
    assert any("retrieval augmented generation" in v for v in variants)
    assert "what is rag" in variants
    assert "how does ci work" in variants


def test_rewrite_queries_with_no_abbreviation_or_connective_returns_just_the_original():
    assert rewrite_queries("how does caching reduce cost") == ["how does caching reduce cost"]
