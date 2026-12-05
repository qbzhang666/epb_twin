# -*- coding: utf-8 -*-
"""Disc cutter forces from the DEM runs against the CSM model, and the cutterhead totals against the record.

    python -m epb_twin.dem.post [results]   -> results/dem_summary.xlsx, figures/Fig_DEM_cutter.pdf
    python -m epb_twin.dem.post --reference  the runs of the paper (epb_twin/dem/reference)

Per disc: mean normal and rolling force in the steady part of the cut, disc A (unrelieved) and disc B (beside A's
groove at spacing s). Cutterhead: n discs (one per track, R / s) x the mean force of disc B, and the cutting torque
F_r x sum of the track radii; the record's contact force and torque (window means) are written beside them when
given (DEM_RECORD="W1:29511:24.1;W3:28416:23.9", kN and MN m) for comparison.
"""
import glob, json, math, os, sys
import numpy as np

HERE = os.getcwd(); _A = sys.argv[1:] if __name__ == "__main__" else []
RES = (os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference") if _A[:1] == ["--reference"] else
       _A[0] if _A else os.path.join(HERE, "results"))
OUT = os.path.join(HERE, "results") if _A[:1] == ["--reference"] else RES
from ..loads import csm_cutter_forces_kn                                                    # noqa: E402

UCS = float(os.environ.get("DEM_UCS_TARGET", 15.0)); R_CUT = 0.2413; TIP = 0.015; R_HEAD = 15.61 / 2


def main():
    import pandas as pd
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "dem_lcm_*.json"))):
        d = json.load(open(f)); s = d["spacing_mm"] / 1e3
        fn_c, fr_c, _ = csm_cutter_forces_kn(UCS, d["penetration_mm"], R_CUT, TIP, s, 0.10)
        n = max(int(round(R_HEAD / s)), 1); rsum = s * n * (n + 1) / 2
        for disc in ("A", "B"):
            if disc in d:
                rows.append(dict(case=d["tag"], disc=disc, penetration_mm=d["penetration_mm"], spacing_mm=d["spacing_mm"],
                                 v_m_s=d["v_m_s"], Fn_DEM_kN=d[disc]["Fn_mean_kN"], Fr_DEM_kN=d[disc]["Fr_mean_kN"],
                                 Fn_peak_DEM_kN=d[disc]["Fn_peak_kN"], Fn_CSM_kN=round(fn_c, 2), Fr_CSM_kN=round(fr_c, 3),
                                 n_discs=n, head_thrust_DEM_MN=round(n * d[disc]["Fn_mean_kN"] / 1e3, 2),
                                 head_thrust_CSM_MN=round(n * fn_c / 1e3, 2),
                                 cutting_torque_DEM_MNm=round(rsum * d[disc]["Fr_mean_kN"] / 1e3, 2),
                                 cutting_torque_CSM_MNm=round(rsum * fr_c / 1e3, 2)))
    cal = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "dem_[ubd]*_*.json")))]
    df = pd.DataFrame(rows); cf = pd.DataFrame([{k: v for k, v in c.items() if k not in ("params", "particles")} for c in cal])
    rec = [dict(window=w.split(":")[0], contact_force_kN=float(w.split(":")[1]), torque_MNm=float(w.split(":")[2]))
           for w in os.environ.get("DEM_RECORD", "").split(";") if w]
    os.makedirs(OUT, exist_ok=True)
    try:
        with pd.ExcelWriter(os.path.join(OUT, "dem_summary.xlsx")) as xw:
            df.to_excel(xw, sheet_name="cutting", index=False); cf.to_excel(xw, sheet_name="calibration", index=False)
            if rec:
                pd.DataFrame(rec).to_excel(xw, sheet_name="record", index=False)
            if cal:
                pd.DataFrame([c["params"] for c in cal[:1]]).to_excel(xw, sheet_name="parameters", index=False)
    except ImportError:                                                   # no openpyxl: plain csv files
        df.to_csv(os.path.join(OUT, "dem_summary_cutting.csv"), index=False)
        cf.to_csv(os.path.join(OUT, "dem_summary_calibration.csv"), index=False)
    if len(df):
        try:
            fig_(df)
        except ImportError:
            print("matplotlib not installed: no figure")
    print(df.to_string(index=False) if len(df) else "no cutting results"); print(cf.to_string(index=False) if len(cf) else "")


def fig_(df):
    import matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})  # TrueType fonts in PDFs, not Type 3
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "cmr10", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 9, "axes.unicode_minus": False})
    MAL, CAR, INK = "#1f7a5c", "#a3203a", "#333333"                      # malachite, carmine
    base = df.case.str.match(r"^p\d\d$")                                 # the penetration series (spacing 90 mm)
    b = df[base & (df.disc == "B")].sort_values("penetration_mm"); a = df[base & (df.disc == "A")].sort_values("penetration_mm")
    e = df[df.case.str.endswith("_in")]
    p = np.linspace(2, 25, 60); csm = [csm_cutter_forces_kn(UCS, q, R_CUT, TIP, 0.09, 0.10) for q in p]
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6), constrained_layout=True)
    ax[0].plot(p, [c[0] for c in csm], color=INK, lw=1.0, label="CSM")
    ax[0].plot(a.penetration_mm, a.Fn_DEM_kN, "o--", color=CAR, ms=4, lw=0.8, mfc="white", label="DEM, first groove")
    ax[0].plot(b.penetration_mm, b.Fn_DEM_kN, "o-", color=MAL, ms=4, lw=1.0, label="DEM, beside groove")
    if len(e):
        ax[0].plot(e.penetration_mm, e.Fn_DEM_kN, "D", color=INK, ms=4, mfc="white", label="DEM, embedded start")
        ax[1].plot(e.penetration_mm, e.Fr_DEM_kN, "D", color=INK, ms=4, mfc="white")
    ax[0].set_xlabel("Penetration, $p$ (mm)"); ax[0].set_ylabel("Normal force, $F_n$ (kN)"); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(p, [c[1] for c in csm], color=INK, lw=1.0)
    ax[1].plot(a.penetration_mm, a.Fr_DEM_kN, "o--", color=CAR, ms=4, lw=0.8, mfc="white")
    ax[1].plot(b.penetration_mm, b.Fr_DEM_kN, "o-", color=MAL, ms=4, lw=1.0)
    ax[1].set_xlabel("Penetration, $p$ (mm)"); ax[1].set_ylabel("Rolling force, $F_r$ (kN)")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figures", "Fig_DEM_cutter.pdf")); fig.savefig(os.path.join(HERE, "figures", "Fig_DEM_cutter.png"), dpi=300)


if __name__ == "__main__":
    main()
