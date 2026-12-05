import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "history_aware_demo",
    Path(__file__).resolve().parents[1] / "scripts" / "history_aware_demo.py",
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_executes_and_shows_the_retrieval_changed(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "Retrieved from the literal follow-up" in out
    assert "Retrieved from the contextualized follow-up" in out
    assert "retrieval changed: True" in out
