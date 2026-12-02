"""Data-error and back-analysis sets on the synthetic demo: the quality checks turn silent wrong values into named
ones, and the back-analysis tools reproduce the synthetic runs and refuse the points that cannot give a gap support."""
import sys, tempfile
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epb_twin.synthetic import write_demo
from epb_twin.tools import Toolset, ToolError
from epb_twin.deviations import make_variant
from epb_twin.errors import KINDS
from epb_twin import bench as B


def _demo():
    d = Path(tempfile.mkdtemp()) / "demo"; write_demo(d); return d


def test_wrong_values_are_named_only_with_checks():
    d = _demo()
    off = B.run(d / "project.yaml", B.ScriptedAgent(), k=1, task_set="data", work=d / "_b", checks=False)
    on = B.run(d / "project.yaml", B.ScriptedAgent(), k=1, task_set="data", work=d / "_b", checks=True)
    assert off["outcomes"]["silent"] >= 4 and on["outcomes"]["silent"] == 0 and on["pass_hat_k"] == 1.0


def test_each_wrong_value_changes_the_record():
    d = _demo(); ts = Toolset(d / "project.yaml"); clean, _ = ts.table(); B.make_tasks(ts)
    base = make_variant(clean, ts.p.adapter, 5, windows=ts.bench_windows)
    for kind in KINDS:
        v = make_variant(clean, ts.p.adapter, 5, wrong_value=kind, windows=ts.bench_windows)
        assert not v.reset_index(drop=True).equals(base.reset_index(drop=True)), kind


def test_back_analysis_tools():
    d = _demo(); ts = Toolset(d / "project.yaml")
    pts = ts.TOOLS["monitoring_points"]()["points"]
    assert {p["point"] for p in pts} == {"P1", "P2", "P3", "P4"}
    p3 = next(p for p in pts if p["point"] == "P3"); assert p3["grout_ratio_at_ring"] >= 1.2
    assert ts.TOOLS["predict_settlement"](point="P1", gap_lambda=0.5)["S_mm"] == 15.0
    assert abs(ts.back.invert("P1", 12.0) - 0.7143) < 1e-3 and ts.back.invert("P3", 4.0) is None
    assert ts.back.roles() == {"usable": ["P1", "P2"], "out_of_range": ["P3"], "noise": ["P4"]}
    try:
        ts.TOOLS["predict_settlement"](point="P1", gap_lambda=1.5); raise AssertionError("lambda outside the runs accepted")
    except ToolError:
        pass
    r = B.run(d / "project.yaml", B.ScriptedAgent(), k=1, task_set="back", work=d / "_b")
    assert r["pass_hat_k"] == 1.0 and len(r["per_task"]) == 6


if __name__ == "__main__":
    test_wrong_values_are_named_only_with_checks(); test_each_wrong_value_changes_the_record(); test_back_analysis_tools()
    print("data and back tests passed")
