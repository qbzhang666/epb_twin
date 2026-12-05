# -*- coding: utf-8 -*-
"""Bonded-particle (Kratos DEMApplication, parallel bond model) tests of a weak rock and of a disc cutter cutting it.

    python -m epb_twin.dem.cut ucs --tag u1             uniaxial compression of a prism between rigid platens
    python -m epb_twin.dem.cut dtt --tag d1             direct tension of a prism
    python -m epb_twin.dem.cut bts --tag b1             Brazilian test of a disc between rigid platens
    python -m epb_twin.dem.cut ind --tag i1             vertical indentation by the disc
    python -m epb_twin.dem.cut lcm --tag c1 --pen 6     linear cutting: one disc, then a second disc at spacing s in
                                                        the relieved rock beside the first groove (steady state)

Parameters are environment variables (DEM_*), so that a cluster array can sweep them; results go to
results/dem_<mode>_<tag>.json in the working directory (DEM_RESULTS to change it), and the force histories to
.csv. Needs the [dem] extra (Kratos DEMApplication 10.4.3 and scipy). The runs of the paper are in reference/. Frame: x = cutting direction, y = across the
grooves, z up; the rock surface is z = 0. The disc rolls without slip (angular velocity v / R about +y).

Calibration targets (intact siltstone of the case, assumed): UCS 15 MPa, tensile strength 1.5 MPa, E about 3 GPa.
The contact model is the one of Rojek et al. (2011) and Labra et al. (2017) for rock cutting with the DEM:
bonded spheres whose bonds break in tension or shear and then act as frictional contacts.
"""
import json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from .pack import pack_box, stats                                             # noqa: E402

_ARGV = sys.argv[1:] if __name__ == "__main__" else ["params"]
MODE = _ARGV[0]; ARGS = dict(zip(_ARGV[1::2], _ARGV[2::2])); ENV = os.environ.get
TAG = ARGS.get("--tag", "t")
RES = os.environ.get("DEM_RESULTS", os.path.join(os.getcwd(), "results"))
if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)

# particles
R_MIN = float(ENV("DEM_RMIN", 0.002)); R_MAX = float(ENV("DEM_RMAX", 0.003)); PHI = float(ENV("DEM_PHI", 0.58))
RHO = float(ENV("DEM_RHO", 2400.0)); SEED = int(ENV("DEM_SEED", 1))
# parallel bond model (bonds) and particle contacts
E_P = float(ENV("DEM_E", 3.0e9)); NU = float(ENV("DEM_NU", 0.25))
E_B = float(ENV("DEM_EB", 3.0e9)); KNKS = float(ENV("DEM_KNKS", 2.5))
SIG_B = float(ENV("DEM_SIGB", 6.0e6)); TAU_B = float(ENV("DEM_TAUB", 12.0e6)); FRIC_B = float(ENV("DEM_FRICB", 30.0))
MU_P = float(ENV("DEM_MU", 0.5)); MU_W = float(ENV("DEM_MUW", 0.3)); RAD_F = float(ENV("DEM_RADF", 1.0))
DAMP = float(ENV("DEM_DAMP", 0.0)); REST = float(ENV("DEM_REST", 0.2))
GRAV = float(ENV("DEM_G", 0.0))                                       # gravity (m/s2); 0 = none
DT = float(ENV("DEM_DT", 4e-7)); THREADS = int(ENV("OMP_NUM_THREADS", 2))
# cutter (machine file: 19 in disc, 15 mm tip, spacing 90 mm)
R_CUT = float(ENV("DEM_RCUT", 0.2413)); TIP = float(ENV("DEM_TIP", 0.015)); FLANK = float(ENV("DEM_FLANK_DEG", 20.0))
SPACING = float(ENV("DEM_SPACING", 0.09)); V_CUT = float(ENV("DEM_V", 1.0))


# ------------------------------------------------------------------------------------------------ writers
def write_spheres(path, x, r, skin, groups=None):
    with open(path, "w") as f:
        f.write("Begin ModelPartData\nEnd ModelPartData\n\nBegin Properties 0\nEnd Properties\n\nBegin Nodes\n")
        for i, p in enumerate(x, 1):
            f.write(f"{i} {p[0]:.7f} {p[1]:.7f} {p[2]:.7f}\n")
        f.write("End Nodes\n\nBegin Elements SphericContinuumParticle3D\n")
        for i in range(1, len(x) + 1):
            f.write(f"{i} 0 {i}\n")
        f.write("End Elements\n\nBegin NodalData RADIUS\n")
        for i, ri in enumerate(r, 1):
            f.write(f"{i} 0 {ri:.7f}\n")
        f.write("End NodalData\n\nBegin NodalData COHESIVE_GROUP\n")
        for i in range(1, len(x) + 1):
            f.write(f"{i} 0 1\n")
        f.write("End NodalData\n\nBegin NodalData SKIN_SPHERE\n")
        for i in np.flatnonzero(skin) + 1:
            f.write(f"{i} 0 1\n")
        f.write("End NodalData\n\nBegin SubModelPart DEMParts_Body\nBegin SubModelPartNodes\n")
        f.write("\n".join(str(i) for i in range(1, len(x) + 1)))
        f.write("\nEnd SubModelPartNodes\nBegin SubModelPartElements\n")
        f.write("\n".join(str(i) for i in range(1, len(x) + 1)))
        f.write("\nEnd SubModelPartElements\nEnd SubModelPart\n")
        for g, idx in (groups or {}).items():
            f.write(f"\nBegin SubModelPart {g}\nBegin SubModelPartNodes\n" + "\n".join(str(i + 1) for i in idx)
                    + "\nEnd SubModelPartNodes\nBegin SubModelPartElements\n" + "\n".join(str(i + 1) for i in idx)
                    + "\nEnd SubModelPartElements\nEnd SubModelPart\n")


def write_walls(path, walls, node0=1, cond0=1):
    """walls: list of dict(name, nodes[n,3], tris[m,3] (0-based), v=(..), w=(..), c=(..), start=0, integrate=1)."""
    with open(path, "w") as f:
        f.write("Begin ModelPartData\nEnd ModelPartData\n\nBegin Properties 0\nEnd Properties\n\nBegin Nodes\n")
        nid = node0; offs = []
        for w in walls:
            offs.append(nid)
            for p in w["nodes"]:
                f.write(f"{nid} {p[0]:.7f} {p[1]:.7f} {p[2]:.7f}\n"); nid += 1
        f.write("End Nodes\n\n")
        cid = cond0; cids = []
        for w, o in zip(walls, offs):
            f.write("Begin Conditions RigidFace3D3N\n"); c0 = cid
            for t in w["tris"]:
                f.write(f"{cid} 0 {t[0] + o} {t[1] + o} {t[2] + o}\n"); cid += 1
            f.write("End Conditions\n\n"); cids.append((c0, cid))
        for w, o, (c0, c1) in zip(walls, offs, cids):
            v = w.get("v", (0, 0, 0)); a = w.get("w", (0, 0, 0)); c = w.get("c", (0, 0, 0)); t0 = w.get("start", 0.0)
            f.write(f"Begin SubModelPart DEM-FEM-Wall_{w['name']}\n  Begin SubModelPartData\n"
                    f"    LINEAR_VELOCITY [3] ({v[0]},{v[1]},{v[2]})\n    VELOCITY_PERIOD 0.0\n"
                    f"    ANGULAR_VELOCITY [3] ({a[0]},{a[1]},{a[2]})\n    ROTATION_CENTER [3] ({c[0]},{c[1]},{c[2]})\n"
                    f"    ANGULAR_VELOCITY_PERIOD 0.0\n    VELOCITY_START_TIME {t0}\n    VELOCITY_STOP_TIME 100.0\n"
                    f"    ANGULAR_VELOCITY_START_TIME {t0}\n    ANGULAR_VELOCITY_STOP_TIME 100.0\n    FIXED_MESH_OPTION 0\n"
                    f"    RIGID_BODY_MOTION 1\n    FREE_BODY_MOTION 0\n    IS_GHOST 0\n    IDENTIFIER {w['name']}\n"
                    f"    FORCE_INTEGRATION_GROUP {w.get('integrate', 1)}\n  End SubModelPartData\n  Begin SubModelPartNodes\n")
            f.write("\n".join(str(i) for i in range(o, o + len(w["nodes"]))))
            f.write("\n  End SubModelPartNodes\n  Begin SubModelPartConditions\n")
            f.write("\n".join(str(i) for i in range(c0, c1)))
            f.write("\n  End SubModelPartConditions\nEnd SubModelPart\n\n")


def plate(name, x0, x1, y0, y1, z, **kw):
    """A horizontal rectangle at height z (two triangles)."""
    n = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
    return dict(name=name, nodes=n, tris=np.array([[0, 1, 2], [0, 2, 3]]), **kw)


def box_side(name, axis, val, a0, a1, b0, b1, **kw):
    """A rectangle normal to x (axis 0) or y (axis 1) at val, spanning (a0..a1) along the other horizontal axis and
    b0..b1 in z."""
    if axis == 0:
        n = np.array([[val, a0, b0], [val, a1, b0], [val, a1, b1], [val, a0, b1]], float)
    else:
        n = np.array([[a0, val, b0], [a1, val, b0], [a1, val, b1], [a0, val, b1]], float)
    return dict(name=name, nodes=n, tris=np.array([[0, 1, 2], [0, 2, 3]]), **kw)


def disc(name, xc, yc, zc, n_theta=720, **kw):
    """Disc cutter rim as a surface of revolution about the y axis through (xc, yc, zc): flat tip of width TIP at
    radius R_CUT and flanks at FLANK degrees from the disc plane down to R_CUT - 0.06 m, closed by the two sides."""
    h = 0.06; dw = h * math.tan(math.radians(FLANK))
    prof = [(-TIP / 2 - dw, R_CUT - h), (-TIP / 2, R_CUT), (TIP / 2, R_CUT), (TIP / 2 + dw, R_CUT - h)]   # (y, radius)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    nodes = []
    for (yy, rr) in prof:
        for t in th:
            nodes.append((xc + rr * math.sin(t), yc + yy, zc - rr * math.cos(t)))
    nodes = np.array(nodes); tris = []
    for j in range(len(prof) - 1):
        for i in range(n_theta):
            a = j * n_theta + i; b = j * n_theta + (i + 1) % n_theta; c = a + n_theta; d = b + n_theta
            tris += [[a, b, d], [a, d, c]]
    return dict(name=name, nodes=nodes, tris=np.array(tris), c=(xc, yc, zc), **kw)


def materials(path, wall_names):
    rel_pp = {"PARTICLE_MATERIAL": 1, "DEM_DISCONTINUUM_CONSTITUTIVE_LAW_NAME": "DEM_D_Linear_classic",
              "STATIC_FRICTION": MU_P, "DYNAMIC_FRICTION": MU_P, "FRICTION_DECAY": 500, "COEFFICIENT_OF_RESTITUTION": REST,
              "K_ALPHA": 45.0, "DEM_ROLLING_FRICTION_MODEL_NAME": "DEMRollingFrictionModelConstantTorque",
              "ROLLING_FRICTION": 0.0, "ROLLING_FRICTION_WITH_WALLS": 0.0,
              "DEM_CONTINUUM_CONSTITUTIVE_LAW_NAME": ENV("DEM_LAW", "DEM_parallel_bond_Linear"), "BOND_YOUNG_MODULUS": E_B, "BOND_KNKS_RATIO": KNKS,
              "BOND_SIGMA_MAX": SIG_B, "BOND_SIGMA_MAX_DEVIATION": 0.0, "BOND_TAU_ZERO": TAU_B, "BOND_TAU_ZERO_DEVIATION": 0.0,
              "BOND_INTERNAL_FRICC": FRIC_B, "BOND_ROTATIONAL_MOMENT_COEFFICIENT_NORMAL": float(ENV("DEM_MCOEF", 0.1)),
              "BOND_ROTATIONAL_MOMENT_COEFFICIENT_TANGENTIAL": float(ENV("DEM_MCOEF", 0.1)), "BOND_RADIUS_FACTOR": RAD_F, "IS_UNBREAKABLE": False}
    rel_pw = {"PARTICLE_MATERIAL": 1, "DEM_DISCONTINUUM_CONSTITUTIVE_LAW_NAME": "DEM_D_Linear_classic",
              "STATIC_FRICTION": MU_W, "DYNAMIC_FRICTION": MU_W, "FRICTION_DECAY": 500, "WALL_COHESION": 0.0,
              "SEVERITY_OF_WEAR": 0.001, "IMPACT_WEAR_SEVERITY": 0.001, "BRINELL_HARDNESS": 200.0,
              "COEFFICIENT_OF_RESTITUTION": REST, "K_ALPHA": 45.0,
              "DEM_ROLLING_FRICTION_MODEL_NAME": "DEMRollingFrictionModelConstantTorque", "ROLLING_FRICTION": 0.0,
              "ROLLING_FRICTION_WITH_WALLS": 0.0}
    m = {"materials": [{"material_name": "rock", "material_id": 1, "Variables": {"PARTICLE_DENSITY": RHO, "YOUNG_MODULUS": E_P,
                                                                                 "POISSON_RATIO": NU, "PARTICLE_SPHERICITY": 1.0}},
                       {"material_name": "steel", "material_id": 2, "Variables": {"YOUNG_MODULUS": 2.0e11, "POISSON_RATIO": 0.3,
                                                                                  "PARTICLE_SPHERICITY": 1.0, "COMPUTE_WEAR": False}}],
         "material_relations": [{"material_names_list": ["rock", "rock"], "material_ids_list": [1, 1], "Variables": rel_pp},
                                {"material_names_list": ["rock", "steel"], "material_ids_list": [1, 2], "Variables": rel_pw}],
         "material_assignation_table": [["SpheresPart.DEMParts_Body", "rock"]] + [[f"RigidFacePart.DEM-FEM-Wall_{n}", "steel"] for n in wall_names]}
    json.dump(m, open(path, "w"), indent=1)


def project(path, name, t_end, graph_dt, procs=None):
    p = json.load(open(os.path.join(HERE, "template_ProjectParametersDEM.json")))
    p.update({"problem_name": name, "MaxTimeStep": DT, "FinalTime": t_end, "GraphExportFreq": graph_dt, "OutputTimeStep": 1e9,
              "GlobalDamping": DAMP, "RollingFrictionOption": False, "SearchTolerance": 0.1 * R_MIN, "GravityZ": -GRAV,
              "AmplifiedSearchRadiusExtension": 1.10, "CleanIndentationsOption": True, "NeighbourSearchFrequency": 20,
              "PostContactFailureId": False, "PostStressStrainOption": False, "PostSkinSphere": False,
              "BoundingBoxOption": False, "ContactMeshOption": False, "PostElasticForces": False, "PostContactForces": False,
              "PostTotalForces": False, "PostAppliedForces": False, "PostLocalContactForce": False, "PostParticleMoment": False,
              "PostContactSigma": False, "PostContactTau": False, "PostFailureCriterionState": False, "PostDamageRatio": False})
    p["solver_settings"]["material_import_settings"] = {"materials_filename": "MaterialsDEM.json"}
    if procs:
        p["processes"] = {"constraints_process_list": procs}
    json.dump(p, open(path, "w"), indent=1)


# ------------------------------------------------------------------------------------------------ run
def run_case(folder, name, extra_step=None):
    import KratosMultiphysics as KM
    from KratosMultiphysics.DEMApplication.DEM_analysis_stage import DEMAnalysisStage
    KM.Logger.GetDefaultOutput().SetSeverity(KM.Logger.Severity.WARNING if ENV("DEM_QUIET", "1") == "1" else KM.Logger.Severity.INFO)

    class Stage(DEMAnalysisStage):
        def GetMainPath(self):
            return folder

        def FinalizeSolutionStep(self):
            super().FinalizeSolutionStep()
            if extra_step:
                extra_step(self)
    cwd = os.getcwd(); os.chdir(folder)
    try:
        prm = KM.Parameters(open(os.path.join(folder, "ProjectParametersDEM.json")).read())
        Stage(KM.Model(), prm).Run()
    finally:
        os.chdir(cwd)


def graph(folder, name, ident):
    g = os.path.join(folder, f"{name}_Graphs", f"{name}_{ident}_force_graph.grf")
    if not os.path.isfile(g):
        g = os.path.join(folder, f"{name}_Post_Files", f"{name}_{ident}_force_graph.grf")
    return np.loadtxt(g, comments="#")


def specimen(L, origin=(0, 0, 0)):
    x, r = pack_box(L, R_MIN, R_MAX, PHI, SEED, iters=800, origin=origin)
    o = np.asarray(origin); Lv = np.asarray(L)
    skin = ((x - o - r[:, None] < 1.5 * R_MAX) | (o + Lv - x - r[:, None] < 1.5 * R_MAX)).any(1)
    return x, r, skin


def ucs():
    W = float(ENV("DEM_UCS_W", 0.06)); H = float(ENV("DEM_UCS_H", 0.12)); v = float(ENV("DEM_UCS_V", 0.05))
    folder = os.path.join(RES, f"dem_ucs_{TAG}"); os.makedirs(folder, exist_ok=True); name = "ucs"
    x, r, skin = specimen((W, W, H)); st = stats(x, r)
    write_spheres(os.path.join(folder, f"{name}DEM.mdpa"), x, r, skin)
    e = 0.02
    walls = [plate("TOP", -e, W + e, -e, W + e, H, v=(0, 0, -v)), plate("BOTTOM", -e, W + e, -e, W + e, 0.0, v=(0, 0, v))]
    write_walls(os.path.join(folder, f"{name}DEM_FEM_boundary.mdpa"), walls, node0=len(x) + 1, cond0=len(x) + 1)
    materials(os.path.join(folder, "MaterialsDEM.json"), ["TOP", "BOTTOM"])
    eps_end = float(ENV("DEM_UCS_EPS", 0.012)); t_end = eps_end * H / (2 * v)
    project(os.path.join(folder, "ProjectParametersDEM.json"), name, t_end, t_end / 400)
    t0 = time.time(); run_case(folder, name)
    g = graph(folder, name, "TOP"); t = g[:, 0]; F = np.abs(g[:, 3]); eps = 2 * v * t / H; sig = F / W ** 2
    i = int(np.argmax(sig)); j = max(1, int(0.5 * i)); E = (sig[j] - sig[j // 2]) / (eps[j] - eps[j // 2] + 1e-15)
    out = dict(mode="ucs", tag=TAG, particles=st, ucs_MPa=round(float(sig[i]) / 1e6, 3), strain_at_peak=round(float(eps[i]), 5),
               E_GPa=round(float(E) / 1e9, 3), params=params(), seconds=round(time.time() - t0))
    np.savetxt(os.path.join(RES, f"dem_ucs_{TAG}.csv"), np.c_[t, eps, sig / 1e6], delimiter=",", header="t_s,strain,stress_MPa")
    json.dump(out, open(os.path.join(RES, f"dem_ucs_{TAG}.json"), "w"), indent=1); print(json.dumps(out))


def dtt():
    """Direct tension: the top and bottom layers of a prism pulled apart at +-v (z only)."""
    import KratosMultiphysics as KM
    W = float(ENV("DEM_UCS_W", 0.06)); H = float(ENV("DEM_UCS_H", 0.12)); v = float(ENV("DEM_DTT_V", 0.02))
    folder = os.path.join(RES, f"dem_dtt_{TAG}"); os.makedirs(folder, exist_ok=True); name = "dtt"
    x, r, skin = specimen((W, W, H)); st = stats(x, r); t_lay = 2.5 * R_MAX
    top = np.flatnonzero(x[:, 2] > H - t_lay); bot = np.flatnonzero(x[:, 2] < t_lay)
    write_spheres(os.path.join(folder, f"{name}DEM.mdpa"), x, r, skin, groups={"TOPL": top, "BOTL": bot})
    write_walls(os.path.join(folder, f"{name}DEM_FEM_boundary.mdpa"), [], node0=len(x) + 1, cond0=len(x) + 1)
    materials(os.path.join(folder, "MaterialsDEM.json"), [])
    tr = float(ENV("DEM_DTT_EPS", 0.002)) * H / (2 * v) / 20                # velocity ramp time (no start-up shock)
    def con(g, vz):
        return {"python_module": "processes.apply_kinematic_constraints_process", "kratos_module": "KratosMultiphysics.DEMApplication",
                "Parameters": {"model_part_name": f"SpheresPart.{g}",
                               "velocity_constraints_settings": {"constrained": [False, False, True], "value": [0.0, 0.0, f"{vz}*(1.0-exp(-t/{tr}))"], "table": [None, None, None]},
                               "angular_velocity_constraints_settings": {"constrained": [False, False, False], "value": [0.0, 0.0, 0.0], "table": [None, None, None]},
                               "interval": [0.0, 1e30]}}
    t_end = float(ENV("DEM_DTT_EPS", 0.002)) * H / (2 * v)
    project(os.path.join(folder, "ProjectParametersDEM.json"), name, t_end, t_end / 400, procs=[con("TOPL", v), con("BOTL", -v)])
    hist = []
    def step(stage):
        mp = stage.spheres_model_part; t = mp.ProcessInfo[KM.TIME]
        if len(hist) == 0 or t - hist[-1][0] >= t_end / 400:
            sm = mp.GetSubModelPart("TOPL"); Fz = sum(nd.GetSolutionStepValue(KM.TOTAL_FORCES)[2] for nd in sm.Nodes)
            hist.append((t, Fz))
    t0 = time.time(); run_case(folder, name, step)
    h = np.array(hist); sig = -h[:, 1] / W ** 2; eps = 2 * v * h[:, 0] / H
    out = dict(mode="dtt", tag=TAG, particles=st, tensile_MPa=round(float(sig.max()) / 1e6, 3), params=params(), seconds=round(time.time() - t0))
    np.savetxt(os.path.join(RES, f"dem_dtt_{TAG}.csv"), np.c_[h[:, 0], eps, sig / 1e6], delimiter=",", header="t_s,strain,stress_MPa")
    json.dump(out, open(os.path.join(RES, f"dem_dtt_{TAG}.json"), "w"), indent=1); print(json.dumps(out))


def bts():
    D = float(ENV("DEM_BTS_D", 0.06)); T = float(ENV("DEM_BTS_T", 0.03)); v = float(ENV("DEM_BTS_V", 0.02))
    folder = os.path.join(RES, f"dem_bts_{TAG}"); os.makedirs(folder, exist_ok=True); name = "bts"
    x, r, _ = specimen((D, T, D))                                      # disc axis along y, cut from a prism
    c = np.array([D / 2, 0, D / 2]); d = np.hypot(x[:, 0] - c[0], x[:, 2] - c[2]); keep = d + r <= D / 2
    x, r = x[keep], r[keep]; skin = (d[keep] + r > D / 2 - 1.5 * R_MAX) | (x[:, 1] - r < 1.5 * R_MAX) | (T - x[:, 1] - r < 1.5 * R_MAX)
    st = stats(x, r)
    write_spheres(os.path.join(folder, f"{name}DEM.mdpa"), x, r, skin)
    e = 0.02
    zt, zb = float((x[:, 2] + r).max()), float((x[:, 2] - r).min())         # platens touching the disc
    walls = [plate("TOP", -e, D + e, -e, T + e, zt, v=(0, 0, -v)), plate("BOTTOM", -e, D + e, -e, T + e, zb, v=(0, 0, v))]
    write_walls(os.path.join(folder, f"{name}DEM_FEM_boundary.mdpa"), walls, node0=len(x) + 1, cond0=len(x) + 1)
    materials(os.path.join(folder, "MaterialsDEM.json"), ["TOP", "BOTTOM"])
    t_end = float(ENV("DEM_BTS_DISP", 0.0006)) / (2 * v)
    project(os.path.join(folder, "ProjectParametersDEM.json"), name, t_end, t_end / 400)
    t0 = time.time(); run_case(folder, name)
    g = graph(folder, name, "TOP"); F = np.abs(g[:, 3]); sig_t = 2 * F / (math.pi * D * T)
    out = dict(mode="bts", tag=TAG, particles=st, tensile_MPa=round(float(sig_t.max()) / 1e6, 3), params=params(),
               seconds=round(time.time() - t0))
    np.savetxt(os.path.join(RES, f"dem_bts_{TAG}.csv"), np.c_[g[:, 0], F], delimiter=",", header="t_s,F_N")
    json.dump(out, open(os.path.join(RES, f"dem_bts_{TAG}.json"), "w"), indent=1); print(json.dumps(out))


def lcm():
    """Rock block Lx x Ly x Lz (surface z = 0) in a rigid box open at the top. Disc A cuts along y = yA at
    penetration p; disc B follows at y = yA + s, a distance DX behind, so that it cuts beside A's groove."""
    p = float(ARGS.get("--pen", ENV("DEM_PEN", 6))) / 1000.0
    Lx = float(ENV("DEM_LX", 0.40)); Ly = float(ENV("DEM_LY", 0.24)); Lz = float(ENV("DEM_LZ", 0.10))
    DX = float(ENV("DEM_DX", 0.20)); two = ENV("DEM_TWO", "1") == "1"
    folder = os.path.join(RES, f"dem_lcm_{TAG}"); os.makedirs(folder, exist_ok=True); name = "lcm"
    x, r, skin = specimen((Lx, Ly, Lz), origin=(0, 0, -Lz))
    e = 0.01; yA = Ly / 2 - (SPACING / 2 if two else 0.0); yB = yA + SPACING
    w_ = V_CUT / R_CUT; x0 = -math.sqrt(2 * R_CUT * p) - 0.005             # start just before the block
    X_IN = float(ENV("DEM_START_IN", 0.0))                               # > 0: start embedded at x = X_IN (no entry chip)
    if X_IN > 0:
        x0 = X_IN; zc = R_CUT - p; dw = 0.06 * math.tan(math.radians(FLANK))
        for yc in [yA]:                                                # disc B starts behind the block and enters it
            rr = np.hypot(x[:, 0] - x0, x[:, 2] - zc); hw = TIP / 2 + np.clip(R_CUT - rr, 0, None) / 0.06 * dw
            inside = (rr < R_CUT + r) & (np.abs(x[:, 1] - yc) < hw + r)
            x, r, skin = x[~inside], r[~inside], skin[~inside]
    st = stats(x, r)
    write_spheres(os.path.join(folder, f"{name}DEM.mdpa"), x, r, skin)
    walls = [plate("BASE", -e, Lx + e, -e, Ly + e, -Lz, integrate=0),
             box_side("X0", 0, 0.0, -e, Ly + e, -Lz, 0.0, integrate=0), box_side("X1", 0, Lx, -e, Ly + e, -Lz, 0.0, integrate=0),
             box_side("Y0", 1, 0.0, -e, Lx + e, -Lz, 0.0, integrate=0), box_side("Y1", 1, Ly, -e, Lx + e, -Lz, 0.0, integrate=0),
             disc("A", x0, yA, R_CUT - p, v=(V_CUT, 0, 0), w=(0, w_, 0))]
    if two:
        walls.append(disc("B", x0 - DX, yB, R_CUT - p, v=(V_CUT, 0, 0), w=(0, w_, 0)))
    write_walls(os.path.join(folder, f"{name}DEM_FEM_boundary.mdpa"), walls, node0=len(x) + 1, cond0=len(x) + 1)
    materials(os.path.join(folder, "MaterialsDEM.json"), [w["name"] for w in walls])
    t_end = float(ENV("DEM_T_END", (Lx + (DX if two else 0.0) - 0.02 - x0) / V_CUT))
    project(os.path.join(folder, "ProjectParametersDEM.json"), name, t_end, 2e-4)
    dbg = []
    SNAP = float(ENV("DEM_SNAP_DT", 0.0)); snap = dict(t=[], u=[], nxt=0.0)   # > 0: particle snapshots every SNAP s
    def step(stage):
        import KratosMultiphysics as KM
        if SNAP > 0 and stage.time >= snap["nxt"] - 1e-12:
            u = np.full((len(x), 3), np.nan, np.float32)
            for n_ in stage.spheres_model_part.Nodes:
                k_ = n_.Id - 1
                if k_ < len(x):
                    u[k_] = (n_.X - x[k_, 0], n_.Y - x[k_, 1], n_.Z - x[k_, 2])
            snap["t"].append(stage.time); snap["u"].append(u.astype(np.float16)); snap["nxt"] += SNAP
        if ENV("DEM_DEBUG") and stage.rigid_face_model_part.ProcessInfo[KM.TIME_STEPS] % 2000 == 0:
            sm = stage.rigid_face_model_part.GetSubModelPart("DEM-FEM-Wall_A"); nd = sm.Nodes
            P_ = np.array([[n.X, n.Y, n.Z] for n in nd]); lo = P_[np.argmin(P_[:, 2])]
            print(f"t {stage.time:.4f} disc A centre x {P_[:, 0].mean():.4f} z {P_[:, 2].mean():.4f}, lowest node x {lo[0]:.4f} z {lo[2]:.4f}", flush=True)
    t0 = time.time(); run_case(folder, name, step)
    if SNAP > 0:                                                          # displacement snapshots for 3D figures and animation
        np.savez_compressed(os.path.join(RES, f"dem_snap_{TAG}.npz"), x0=x.astype(np.float32), r=r.astype(np.float32),
                            t=np.array(snap["t"]), u=np.array(snap["u"]), box=np.array([Lx, Ly, Lz]),
                            disc=np.array([x0, yA, R_CUT - p, V_CUT, R_CUT, TIP, FLANK, yB if two else np.nan, DX if two else 0.0]))
    out = dict(mode="lcm", tag=TAG, particles=st, penetration_mm=p * 1e3, spacing_mm=SPACING * 1e3, v_m_s=V_CUT, params=params())
    for d_, lag in (("A", 0.0), ("B", DX)) if two else (("A", 0.0),):
        g = graph(folder, name, d_); t = g[:, 0]; xc = x0 - lag + V_CUT * t   # disc centre x
        Fn = g[:, 3]; Fr = -g[:, 1]                                        # force of the rock on the disc: up (+z) and backwards (-x)
        ss = (xc > 0.25 * Lx) & (xc < Lx - 0.25 * Lx)                       # steady part, away from the block ends
        out[d_] = dict(Fn_mean_kN=round(float(Fn[ss].mean()) / 1e3, 2), Fn_peak_kN=round(float(Fn[ss].max()) / 1e3, 2),
                       Fr_mean_kN=round(float(Fr[ss].mean()) / 1e3, 3), n_samples=int(ss.sum()))
        np.savetxt(os.path.join(RES, f"dem_lcm_{TAG}_{d_}.csv"), np.c_[t, xc, Fn, Fr], delimiter=",", header="t_s,x_centre_m,Fn_N,Fr_N")
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(os.path.join(RES, f"dem_lcm_{TAG}.json"), "w"), indent=1); print(json.dumps(out))


def ind():
    """Vertical indentation of the (non-rolling) disc into the block: force against depth."""
    Lx = float(ENV("DEM_LX", 0.20)); Ly = float(ENV("DEM_LY", 0.10)); Lz = float(ENV("DEM_LZ", 0.06))
    vi = float(ENV("DEM_VI", 0.05)); dmax = float(ENV("DEM_DMAX", 0.010))
    folder = os.path.join(RES, f"dem_ind_{TAG}"); os.makedirs(folder, exist_ok=True); name = "ind"
    x, r, skin = specimen((Lx, Ly, Lz), origin=(0, 0, -Lz)); st = stats(x, r); z_top = float((x[:, 2] + r).max())
    write_spheres(os.path.join(folder, f"{name}DEM.mdpa"), x, r, skin)
    e = 0.01
    walls = [plate("BASE", -e, Lx + e, -e, Ly + e, -Lz, integrate=0),
             box_side("X0", 0, 0.0, -e, Ly + e, -Lz, 0.0, integrate=0), box_side("X1", 0, Lx, -e, Ly + e, -Lz, 0.0, integrate=0),
             box_side("Y0", 1, 0.0, -e, Lx + e, -Lz, 0.0, integrate=0), box_side("Y1", 1, Ly, -e, Lx + e, -Lz, 0.0, integrate=0),
             disc("A", Lx / 2, Ly / 2, R_CUT + 0.0005, v=(0, 0, -vi))]
    write_walls(os.path.join(folder, f"{name}DEM_FEM_boundary.mdpa"), walls, node0=len(x) + 1, cond0=len(x) + 1)
    materials(os.path.join(folder, "MaterialsDEM.json"), [w["name"] for w in walls])
    t_end = (dmax + 0.0005) / vi
    project(os.path.join(folder, "ProjectParametersDEM.json"), name, t_end, t_end / 300)
    t0 = time.time(); run_case(folder, name)
    g = graph(folder, name, "A"); d = vi * g[:, 0] - 0.0005; Fn = g[:, 3]
    out = dict(mode="ind", tag=TAG, particles=st, z_top=z_top, params=params(), seconds=round(time.time() - t0),
               F_kN_at_mm={str(m): round(float(np.interp(m / 1000, d, Fn)) / 1e3, 2) for m in (2, 4, 6, 8, 10) if m / 1000 <= dmax})
    np.savetxt(os.path.join(RES, f"dem_ind_{TAG}.csv"), np.c_[d, Fn], delimiter=",", header="depth_m,Fn_N")
    json.dump(out, open(os.path.join(RES, f"dem_ind_{TAG}.json"), "w"), indent=1); print(json.dumps(out))


def params():
    return dict(r_min_mm=R_MIN * 1e3, r_max_mm=R_MAX * 1e3, phi=PHI, rho=RHO, E_particle_GPa=E_P / 1e9, E_bond_GPa=E_B / 1e9,
                kn_ks=KNKS, bond_tensile_MPa=SIG_B / 1e6, bond_cohesion_MPa=TAU_B / 1e6, bond_friction_deg=FRIC_B,
                friction=MU_P, wall_friction=MU_W, radius_factor=RAD_F, gravity=GRAV, moment_coef=float(ENV("DEM_MCOEF", 0.1)), dt=DT, damping=DAMP)


if __name__ == "__main__":
    {"ucs": ucs, "bts": bts, "dtt": dtt, "lcm": lcm, "ind": ind}[MODE]()
