from pathlib import Path

import pytest

from rag_assistant.loaders import (
    clean_document,
    iter_documents,
    load_document,
    normalize_whitespace,
    strip_frontmatter,
    strip_html_tags,
)


def test_strip_frontmatter_removes_a_leading_yaml_block():
    text = "---\ntitle: Example\ntags: [a, b]\n---\nActual content starts here.\n"
    assert strip_frontmatter(text) == "Actual content starts here.\n"


def test_strip_frontmatter_leaves_text_with_no_leading_block_untouched():
    text = (
        "No front matter here.\n---\nThis dashed line is mid-document, not a header.\n"
    )
    assert strip_frontmatter(text) == text


def test_strip_frontmatter_ignores_a_dashed_line_that_is_not_at_the_very_start():
    text = "Some intro.\n\n---\ntitle: not frontmatter, this starts on line 3\n---\n"
    assert strip_frontmatter(text) == text


def test_strip_html_tags_keeps_the_text_between_tags():
    assert strip_html_tags("<p>Hello <b>world</b></p>") == " Hello  world  "


def test_strip_html_tags_is_a_no_op_on_plain_text():
    assert (
        strip_html_tags("no markup at all, just words")
        == "no markup at all, just words"
    )


def test_normalize_whitespace_collapses_long_blank_runs():
    assert normalize_whitespace("a\n\n\n\n\nb") == "a\n\nb"


def test_normalize_whitespace_strips_trailing_line_whitespace():
    assert normalize_whitespace("a   \nb\t\n") == "a\nb\n"


def test_clean_document_applies_all_three_steps_in_order():
    text = "---\ntitle: X\n---\n<p>Hello</p>\n\n\n\nworld\n"
    cleaned = clean_document(text)
    assert "title: X" not in cleaned
    assert "<p>" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "Hello" in cleaned and "world" in cleaned


def test_load_document_dispatches_markdown_and_text_identically(tmp_path: Path):
    md = tmp_path / "note.md"
    txt = tmp_path / "note.txt"
    body = "---\ntitle: X\n---\nSame body.\n"
    md.write_text(body, encoding="utf-8")
    txt.write_text(body, encoding="utf-8")
    assert load_document(md) == load_document(txt)


def test_load_document_rejects_an_unregistered_extension(tmp_path: Path):
    pdf = tmp_path / "note.pdf"
    pdf.write_bytes(b"%PDF-1.4 not a real pdf")
    with pytest.raises(ValueError, match="no loader registered"):
        load_document(pdf)


def test_iter_documents_returns_sorted_filename_text_pairs(tmp_path: Path):
    (tmp_path / "b.md").write_text("second", encoding="utf-8")
    (tmp_path / "a.md").write_text("first", encoding="utf-8")
    docs = iter_documents(tmp_path)
    assert [name for name, _ in docs] == ["a.md", "b.md"]
    assert [text for _, text in docs] == ["first", "second"]


def test_iter_documents_can_be_restricted_to_an_extension_set(tmp_path: Path):
    (tmp_path / "a.md").write_text("markdown", encoding="utf-8")
    (tmp_path / "b.txt").write_text("plain", encoding="utf-8")
    (tmp_path / "c.rst").write_text(
        "unsupported, should be skipped entirely", encoding="utf-8"
    )
    docs = iter_documents(tmp_path, extensions=(".md", ".txt"))
    assert {name for name, _ in docs} == {"a.md", "b.txt"}


def test_strip_html_tags_drops_script_and_style_contents_entirely():
    html = "<p>Visible text</p><script>var x = 1;</script><style>.a{color:red}</style>"
    cleaned = strip_html_tags(html)
    assert "var x" not in cleaned
    assert "color:red" not in cleaned
    assert "Visible text" in cleaned


def test_strip_html_tags_decodes_common_entities():
    assert strip_html_tags("Tom &amp; Jerry &lt;3") == "Tom & Jerry <3"


def test_strip_control_characters_removes_non_printing_bytes_but_keeps_newlines_and_tabs():
    from rag_assistant.loaders import strip_control_characters

    text = "a\x00b\x0cc\td\ne"
    assert strip_control_characters(text) == "ab" + "c\td\ne"


def test_load_document_supports_html(tmp_path: Path):
    html = tmp_path / "page.html"
    html.write_text(
        "<html><body><p>Hello <b>world</b></p></body></html>", encoding="utf-8"
    )
    cleaned = load_document(html)
    assert "<p>" not in cleaned
    assert "Hello" in cleaned and "world" in cleaned


def test_iter_documents_can_include_html(tmp_path: Path):
    (tmp_path / "a.md").write_text("markdown", encoding="utf-8")
    (tmp_path / "b.html").write_text("<p>html</p>", encoding="utf-8")
    docs = iter_documents(tmp_path, extensions=(".md", ".html"))
    assert {name for name, _ in docs} == {"a.md", "b.html"}
