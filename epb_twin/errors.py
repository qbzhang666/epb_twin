"""Seeded wrong values (layer 3): errors of substance that normalisation of form cannot absorb, added to a record
variant on top of the formatting errors of deviations.py. Each error is local to the window or drive a task asks
about; the reference answers come from the clean record.

  unit_kpa  : three rings of window A carry the crown face pressure in kPa, unlabelled (x100)
  gap       : three consecutive rings of window A are missing from the record
  dup       : six rings of window B appear twice under the same revision, the copy kept with conflicting values
  geom      : 25 rings (or a window length, if longer) of drive 1 outside window A log a soil thickness of 2.5
              times the cover
  thrust_mn : one ring in ten of drive 1 logs thrust in MN instead of kN
  stuck     : the face-pressure logger repeats one value over 30 rings of window B (fewer if the window is shorter)
"""
import numpy as np
import pandas as pd

KINDS = ("unit_kpa", "gap", "dup", "geom", "thrust_mn", "stuck")


def _rings(clean, w):
    d, r0, n = w
    m = (clean.drive.astype(str) == d) & clean.has_context.astype(bool) & clean.ring_no.between(r0, r0 + n - 1)
    return np.sort(clean[m].ring_no.to_numpy())


def _val(clean, d, ring, col):
    return float(clean[(clean.drive.astype(str) == d) & (clean.ring_no == ring)][col].iloc[0])


def apply_wrong_value(t, clean, kind, rng, windows):
    """t: variant in standard column names (after the formatting errors); clean: clean standard table;
    windows: {"A": (drive, ring_from, n), "B": (...), "drive": drive of A}. Returns the table with one error."""
    t = t.copy(); A, B = windows["A"], windows["B"]
    on = lambda d, rings: (t.drive.astype(str) == d) & t.ring_no.isin(list(rings))
    if kind == "unit_kpa":
        for r in rng.choice(_rings(clean, A), 3, replace=False):
            t.loc[on(A[0], [r]), "face_crown_bar"] = repr(round(_val(clean, A[0], r, "face_crown_bar") * 100, 1))
    elif kind == "gap":
        r0 = int(rng.integers(A[1] + 3, A[1] + A[2] - 6))
        t = t[~on(A[0], range(r0, r0 + 3))]
    elif kind == "dup":
        rings = rng.choice(_rings(clean, B), 6, replace=False)
        last = t[on(B[0], rings)].copy()
        last["source_rev"] = pd.to_numeric(last["source_rev"], errors="coerce")
        last = last.sort_values("source_rev").drop_duplicates("ring_no", keep="last")
        last["face_crown_bar"] = [repr(round(_val(clean, B[0], r, "face_crown_bar") + 1.5, 3)) for r in last.ring_no]
        last["thrust_kn"] = pd.to_numeric(last["thrust_kn"], errors="coerce") * 1.3
        t = pd.concat([t, last]).reset_index(drop=True)
        rev = pd.to_numeric(t["source_rev"], errors="coerce")
        t["source_rev"] = rev
        # the normaliser keeps the last row of equal (drive, ring, revision): put the conflicting copy last
        t["_c"] = t.index >= len(t) - len(last)
        t = t.sort_values(["drive", "ring_no", "source_rev", "_c"], kind="stable").drop(columns="_c").reset_index(drop=True)
    elif kind == "geom":
        d = windows["drive"]; ring_a = set(_rings(clean, A)) if A[0] == d else set(); L = max(25, int(windows.get("n", 25)))
        ctx = np.sort(clean[(clean.drive.astype(str) == d) & clean.has_context.astype(bool)].ring_no.to_numpy())
        starts = [i for i in range(len(ctx) - L) if ctx[i + L - 1] - ctx[i] == L - 1 and not (set(ctx[i:i + L]) & ring_a)]
        r0 = int(ctx[starts[int(rng.integers(len(starts)))]])
        for r in range(r0, r0 + L):
            m = on(d, [r])
            if m.any():
                t.loc[m, "soil_thickness_m"] = round(_val(clean, d, r, "cover_m") * 2.5, 2)
    elif kind == "thrust_mn":
        d = windows["drive"]; rings = clean[clean.drive.astype(str) == d].ring_no.to_numpy()
        for r in rng.choice(rings, max(1, len(rings) // 10), replace=False):
            t.loc[on(d, [r]), "thrust_kn"] = round(_val(clean, d, r, "thrust_kn") / 1000, 3)
    elif kind == "stuck":
        rings = _rings(clean, B); n = min(30, len(rings) - 2); r0 = int(rng.integers(0, len(rings) - n + 1)); held = rings[r0:r0 + n]
        v = {c: [_val(clean, B[0], r, c) for r in held] for c in ("face_crown_bar", "face_axis_bar")}
        i = int(np.argmax(np.abs(np.array(v["face_crown_bar"]) - np.mean(v["face_crown_bar"]))))
        for c in v:
            t.loc[on(B[0], held), c] = repr(v[c][i])
    else:
        raise ValueError(f"unknown wrong-value kind {kind!r}; one of {KINDS}")
    return t
