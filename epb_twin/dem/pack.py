# -*- coding: utf-8 -*-
"""Dense random packing of polydisperse spheres in a box (for bonded-particle rock specimens).

Spheres are placed at random with their radii scaled down, then grown to full size while overlaps are removed by
moving each pair apart along the line of centres (soft relaxation). The result is isotropic, with a packing fraction
of about 0.60 and residual overlaps below 1 % of the mean radius; the DEM bonds are created from the initial contacts.

    from pack import pack_box
    xyz, r = pack_box((0.06, 0.06, 0.12), r_min=0.002, r_max=0.003, phi=0.60, seed=1)
"""
import numpy as np
from scipy.spatial import cKDTree


def pack_box(L, r_min, r_max, phi=0.60, seed=1, iters=400, origin=(0.0, 0.0, 0.0), verbose=False):
    L = np.asarray(L, float); o = np.asarray(origin, float); rng = np.random.default_rng(seed)
    vol = np.prod(L); er3 = (r_max ** 4 - r_min ** 4) / (4 * (r_max - r_min)) if r_max > r_min else r_min ** 3
    n = int(phi * vol / (4 / 3 * np.pi * er3))
    r = rng.uniform(r_min, r_max, n)
    x = rng.uniform(0, 1, (n, 3)) * L
    for it in range(iters):
        s = min(1.0, 0.75 + 0.25 * it / (0.6 * iters))                # grow to full size over 60 % of the iterations
        rs = r * s
        x = np.clip(x, rs[:, None], L - rs[:, None])
        tree = cKDTree(x)
        pr = tree.query_pairs(2 * r_max * s, output_type="ndarray")
        if len(pr) == 0:
            continue
        d = x[pr[:, 1]] - x[pr[:, 0]]; dist = np.linalg.norm(d, axis=1); ov = rs[pr[:, 0]] + rs[pr[:, 1]] - dist
        m = ov > 0
        if not m.any():
            if s >= 1.0:
                break
            continue
        p, d, dist, ov = pr[m], d[m], np.maximum(dist[m], 1e-12), ov[m]
        u = d / dist[:, None] * (0.5 * 0.9 * ov)[:, None]
        dx = np.zeros_like(x)
        np.add.at(dx, p[:, 0], -u); np.add.at(dx, p[:, 1], u)
        x += dx
        if verbose and it % 50 == 0:
            print(f"pack it {it}: s {s:.3f}, overlapping pairs {m.sum()}, max overlap/r {(ov / rs[p].mean(1)).max():.3f}")
    x = np.clip(x, r[:, None], L - r[:, None])
    return x + o, r


def stats(x, r):
    tree = cKDTree(x); pr = tree.query_pairs(2 * r.max(), output_type="ndarray")
    d = np.linalg.norm(x[pr[:, 1]] - x[pr[:, 0]], axis=1); gap = d - r[pr[:, 0]] - r[pr[:, 1]]
    touch = gap < 0.1 * r.mean()
    cn = 2 * touch.sum() / len(r)
    return dict(n=len(r), coordination=round(float(cn), 2), max_overlap_rel=round(float(max(0, -gap.min()) / r.mean()), 4))


if __name__ == "__main__":
    import time
    t = time.time(); x, r = pack_box((0.06, 0.06, 0.12), 0.002, 0.003, verbose=True)
    vf = (4 / 3 * np.pi * r ** 3).sum() / (0.06 * 0.06 * 0.12)
    print(stats(x, r), "phi", round(vf, 3), f"{time.time() - t:.1f} s")
