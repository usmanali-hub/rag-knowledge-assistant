import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "cost_control_demo",
    Path(__file__).resolve().parents[1] / "scripts" / "cost_control_demo.py",
)
assert SPEC is not None and SPEC.loader is not None
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


def test_run_executes_and_reports_a_nonzero_hit_rate(capsys):
    demo.run()
    out = capsys.readouterr().out
    assert "questions asked: 7" in out
    assert "cache hits:" in out
    assert "estimated cost avoided" in out
