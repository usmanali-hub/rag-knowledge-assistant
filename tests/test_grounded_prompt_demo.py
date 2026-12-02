import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "grounded_prompt_demo",
    Path(__file__).resolve().parents[1] / "scripts" / "grounded_prompt_demo.py",
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_executes_and_shows_all_three_cases(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "Correctly cited answer" in out
    assert "fully_grounded: True" in out
    assert "cites a chunk that was never retrieved" in out
    assert "hallucinated: ['made-up-doc.md#99']" in out
    assert "both share the same context block: True" in out


def test_scripted_answerer_ignores_the_prompt_and_returns_its_fixed_text():
    scripted = demo.ScriptedAnswerer("fixed")
    assert scripted.answer("anything", []) == "fixed"
