from rag_assistant.history import Turn, contextualize_query, looks_like_followup


def test_looks_like_followup_true_for_a_pronoun_opener():
    assert looks_like_followup("that one again, from the start?") is True  # pronoun opener, 6 words


def test_looks_like_followup_true_for_demonstratives_and_connectives():
    assert looks_like_followup("This is confusing") is True
    assert looks_like_followup("And what else?") is True
    assert looks_like_followup("So how does it work") is True


def test_looks_like_followup_true_for_a_short_question():
    assert looks_like_followup("What about latency?") is True  # 3 words, under the default limit


def test_looks_like_followup_false_for_a_normal_standalone_question():
    # Starts with a question word ("why"), not a pronoun - question words are deliberately
    # excluded from the reference-word list so genuine standalone questions aren't misflagged.
    assert looks_like_followup("Why normalise vectors to unit length?") is False


def test_looks_like_followup_false_for_an_empty_question():
    assert looks_like_followup("") is False
    assert looks_like_followup("   ") is False


def test_looks_like_followup_respects_max_words_parameter():
    assert looks_like_followup("one two three four five six", max_words=2) is False
    assert looks_like_followup("one two", max_words=2) is True


def test_contextualize_query_leaves_a_standalone_question_unchanged():
    history = [Turn("Why normalise vectors to unit length?", "...")]
    assert (
        contextualize_query("How does BM25 score documents?", history)
        == "How does BM25 score documents?"
    )


def test_contextualize_query_leaves_the_question_unchanged_with_no_history():
    assert contextualize_query("What about that?", []) == "What about that?"


def test_contextualize_query_expands_a_pronoun_followup_with_the_prior_question():
    history = [Turn("Why normalise vectors to unit length?", "...")]
    expanded = contextualize_query("that one again?", history)
    assert expanded.startswith("that one again?")
    assert "normalise" in expanded


def test_contextualize_query_expands_a_short_followup():
    history = [Turn("Why normalise vectors to unit length?", "...")]
    expanded = contextualize_query("what about latency?", history)
    assert "normalise" in expanded


def test_contextualize_query_uses_only_the_last_max_turns_questions():
    history = [
        Turn("first topic question", "..."),
        Turn("second topic question", "..."),
        Turn("third topic question", "..."),
    ]
    expanded = contextualize_query("and that?", history, max_turns=1)
    assert "third" in expanded
    assert "first" not in expanded and "second" not in expanded


def test_contextualize_query_can_use_more_than_one_prior_turn():
    history = [
        Turn("first topic question", "..."),
        Turn("second topic question", "..."),
    ]
    expanded = contextualize_query("and that?", history, max_turns=2)
    assert "first" in expanded and "second" in expanded
