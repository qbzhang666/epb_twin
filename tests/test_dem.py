"""Disc-cutter DEM: the reference runs of the paper load and agree with the table of the Supplementary Material; the
packing works when scipy is installed; a cutting run needs Kratos DEMApplication and is not run here."""
import json, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
REF = Path(__file__).resolve().parents[1] / "epb_twin" / "dem" / "reference"


def test_reference_runs():
    f = {p.stem: json.loads(p.read_text()) for p in REF.glob("dem_*.json")}
    assert len(f) >= 30
    assert [f[f"dem_lcm_p{p}"]["A"]["Fn_mean_kN"] for p in ("06", "14", "22")] == [2.32, 3.85, 3.76]
    assert abs(f["dem_ucs_cal_ucs"]["ucs_MPa"] - 15.5) < 0.1 and abs(f["dem_ucs_cal_ucs"]["E_GPa"] - 3.5) < 0.1


def test_cut_module_imports_without_kratos():
    from epb_twin.dem import cut
    p = cut.params(); assert p["r_min_mm"] == 2.0 and p["r_max_mm"] == 3.0


def test_packing():
    pytest.importorskip("scipy")
    from epb_twin.dem.pack import pack_box
    import numpy as np
    x, r = pack_box((0.03, 0.03, 0.03), r_min=0.002, r_max=0.003, phi=0.58, seed=1, iters=200)
    phi = (4 / 3 * np.pi * r ** 3).sum() / 0.03 ** 3
    assert len(x) == len(r) > 50 and 0.45 < phi < 0.65
