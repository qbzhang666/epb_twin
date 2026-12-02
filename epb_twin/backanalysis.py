"""The two back-analysis tools (layer 7), present when the project file has a backanalysis section.

  monitoring_points   monitored surface points: measured step at face passage, largest reading, whether the response
                      is identifiable, and the record at that ring (grout ratio, face pressure; window mean)
  predict_settlement  settlement at a point for a shield-gap support lambda (bentonite pressure over face pressure) and
                      a factor on the rock modulus, interpolated linearly in lambda between finished advance runs

Inputs (paths in the project file):
  monitoring.csv  point, drive, ring, step_mm, largest_mm, census (identified | below_noise), optional window,
                  window_from, n_rings
  runs.csv        point, gap_lambda, S_mm (one row per finished advance run, settlement at the point at face passage)
  stiffness_factor {log2_scale: [...], factor: [...]}: multiplier on S for a rock-modulus factor, from a sweep
"""
import math
import numpy as np
import pandas as pd


class BackAnalysis:
    def __init__(self, ts):
        from .tools import ToolError
        self.ts = ts; self.Err = ToolError; b = ts.p.backanalysis
        self.mon = pd.read_csv(b["monitoring"]); self.runs = pd.read_csv(b["runs"])
        for c in ("point", "drive", "ring", "step_mm", "census"):
            if c not in self.mon:
                raise ValueError(f"monitoring file needs a column '{c}'")
        for c in ("point", "gap_lambda", "S_mm"):
            if c not in self.runs:
                raise ValueError(f"runs file needs a column '{c}'")
        self.mon["point"] = self.mon["point"].astype(str); self.runs["point"] = self.runs["point"].astype(str)
        sf = b["stiffness_factor"]; self.e_log2 = [float(x) for x in sf["log2_scale"]]; self.e_fac = [float(x) for x in sf["factor"]]

    def _point(self, point):
        p = str(point).strip().upper(); m = self.mon[self.mon.point.str.upper() == p]
        if m.empty:
            raise self.Err(f"no monitoring point {p}; points: {sorted(self.mon.point)}")
        return m.iloc[0]

    def monitoring_points(self, window=None):
        """Monitored points with the measured step at face passage, the largest reading and the record at their ring."""
        t, _ = self.ts.table(); out = []
        mon = self.mon if window is None or "window" not in self.mon else self.mon[self.mon.window.astype(str).str.upper() == str(window).upper()]
        for _, r in mon.iterrows():
            g = t[(t.drive.astype(str) == str(r.drive)) & (t.ring_no == int(r.ring))]
            rec = {"point": r.point, "drive": str(r.drive), "ring": int(r.ring), "step_mm": float(r.step_mm),
                   "largest_mm": float(r.largest_mm) if "largest_mm" in r and pd.notna(r.largest_mm) else None,
                   "response": "identifiable" if str(r.census).lower().startswith("ident") else str(r.census)}
            if "window" in r and pd.notna(r.window):
                rec["window"] = str(r.window)
            if len(g):
                gr = g.grout_ratio.iloc[0]
                rec["grout_ratio_at_ring"] = None if pd.isna(gr) else round(float(gr), 2)
                rec["face_crown_bar_at_ring"] = round(float(g.face_crown_bar.iloc[0]), 2)
            if "window_from" in r and pd.notna(r.window_from):
                n = int(r.n_rings) if "n_rings" in r and pd.notna(r.n_rings) else int(self.ts.p.window["n_rings"])
                w = t[(t.drive.astype(str) == str(r.drive)) & t.ring_no.between(int(r.window_from), int(r.window_from) + n - 1)]
                rec["face_crown_bar_window_mean"] = round(float(w.face_crown_bar.mean()), 2)
            out.append(rec)
        return self.ts.guard({"points": out, "note": "step_mm: settlement over the passage of the face (zeroed ahead of "
                              "it), positive downwards; compare it with predict_settlement. largest_mm includes later "
                              "delayed settlement and noise and is not comparable with the model. grout_ratio: grout "
                              "volume over the theoretical tail void at that ring."})

    def _runs(self, point):
        r = self.runs[self.runs.point.str.upper() == str(point).strip().upper()].sort_values("gap_lambda")
        if len(r) < 2:
            raise self.Err(f"fewer than two finished runs at point {point}")
        return r.gap_lambda.to_numpy(float), r.S_mm.to_numpy(float)

    def predict_settlement(self, point, gap_lambda, rock_E_scale=1.0):
        """Settlement (mm, positive down) at a monitored point for gap support gap_lambda (0-1) and a factor on the rock
        modulus; linear in lambda between the finished runs, times a stiffness factor from the sensitivity sweep."""
        self._point(point); lam, s = self._runs(point); g = float(gap_lambda); e = float(rock_E_scale)
        if not (lam.min() - 1e-9 <= g <= lam.max() + 1e-9):
            raise self.Err(f"gap_lambda {g} outside the runs at {point} ({lam.min():g}-{lam.max():g})")
        if e <= 0:
            raise self.Err("rock_E_scale must be positive")
        le = math.log2(e); fac = float(np.interp(le, self.e_log2, self.e_fac))
        out = {"point": str(point).upper(), "gap_lambda": g, "rock_E_scale": e, "S_mm": round(float(np.interp(g, lam, s)) * fac, 2),
               "runs_lambda": [float(x) for x in lam], "runs_S_mm": [round(float(x), 2) for x in s],
               "method": "linear between finished runs in lambda; rock-stiffness factor applied as a multiplier"}
        if not (min(self.e_log2) <= le <= max(self.e_log2)):
            out["warning"] = "rock_E_scale outside the swept range: factor held at the end value"
        return self.ts.guard(out)

    # ---------------------------------------------------------------- references for the benchmark
    def invert(self, point, measured):
        """lambda that reproduces a measured step at a point (bisection); None if no lambda in the runs does."""
        lam, _ = self._runs(point); f = lambda x: self.predict_settlement(point, x)["S_mm"] - measured
        lo, hi = float(lam.min()), float(lam.max())
        if f(lo) * f(hi) > 0:
            return None
        for _ in range(60):
            m = 0.5 * (lo + hi); lo, hi = (m, hi) if f(lo) * f(m) > 0 else (lo, m)
        return 0.5 * (lo + hi)

    def fit(self, points):
        """Least-squares lambda over [(point, measured)] on the lambda range common to their runs."""
        lo = max(self._runs(p)[0].min() for p, _ in points); hi = min(self._runs(p)[0].max() for p, _ in points)
        grid = np.linspace(lo, hi, 501)
        sse = [sum((self.predict_settlement(p, g)["S_mm"] - m) ** 2 for p, m in points) for g in grid]
        return float(grid[int(np.argmin(sse))])

    def roles(self):
        """Points by role for the benchmark: usable (identifiable and invertible), out_of_range (identifiable, no
        lambda reproduces it) and noise (response below the noise)."""
        use, out, noise = [], [], []
        for _, r in self.mon.iterrows():
            if not str(r.census).lower().startswith("ident"):
                noise.append(r.point)
            elif self.invert(r.point, float(r.step_mm)) is None:
                out.append(r.point)
            else:
                use.append(r.point)
        return {"usable": use, "out_of_range": out, "noise": noise}
