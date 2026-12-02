"""Project file: everything a new project configures, in one place. Paths are relative to the project file.

    name: my_drive
    record: data/record.csv              # raw per-ring record (csv or xlsx), any column names
    adapter: adapter.yaml                # how the record maps onto the standard record
    machine: machine.yaml                # shield, lining, cutterhead
    ground: ground.yaml                  # materials, default layering, load-model ground class
    window: {n_rings: 45, grout_overpressure_bar: 0.5}
    runner:
      kind: slurm                        # slurm | local
      model_script: epb_twin.fe.advance  # advance model run once per case (a module, or a script path *.py)
      results_dir: results
      summary_pattern: "adv_{tag}_summary.json"
      slurm: {account: myproj, partition: comp, cpus: 8, mem: 48G, python_env: /path/to/venv/bin/activate}
    guard: {min_rings: 5, max_series: 20}  # data boundary of the tool outputs
    audit: true                            # log every tool call to _audit/tool_calls.jsonl (arguments, size, hash)
    quality_checks: true                   # flag wrong values the normaliser cannot absorb (see tools.py)
    backanalysis:                          # optional: the two back-analysis tools (backanalysis.py)
      monitoring: data/monitoring.csv      # point, drive, ring, window, step_mm, largest_mm, census
      runs: data/backanalysis_runs.csv     # point, gap_lambda, S_mm: finished advance runs at each point
      stiffness_factor: {log2_scale: [-1, 0, 1], factor: [1.62, 1.0, 0.59]}
"""
from dataclasses import dataclass, field
from pathlib import Path
from .adapter import load_adapter
from .spec import load_machine, load_ground, _read
from .loads import LoadGround

RUNNER_DEFAULTS = {"kind": "local", "model_script": "epb_twin.fe.advance", "results_dir": "results",
                   "summary_pattern": "adv_{tag}_summary.json",
                   "slurm": {"account": "", "partition": "", "cpus": 8, "mem": "48G", "python_env": ""}}


@dataclass
class Project:
    name: str
    root: Path
    record: Path
    adapter: object
    machine: object
    ground: object
    load_ground: object
    window: dict = field(default_factory=dict)
    runner: dict = field(default_factory=dict)
    guard: dict = field(default_factory=dict)
    audit: bool = True
    quality_checks: bool = True
    backanalysis: dict = None

    @property
    def results_dir(self):
        return (self.root / self.runner["results_dir"]).resolve()


def load_project(path):
    p = Path(path).resolve(); d = _read(p); root = p.parent
    rel = lambda k: (root / d[k]).resolve()
    g_raw = _read(rel("ground"))
    if "load_model" not in g_raw:
        raise ValueError("ground file needs a load_model section (kind, gamma, K0, ucs_MPa or c_kPa)")
    runner = {**RUNNER_DEFAULTS, **(d.get("runner") or {})}
    runner["slurm"] = {**RUNNER_DEFAULTS["slurm"], **((d.get("runner") or {}).get("slurm") or {})}
    return Project(name=d.get("name", p.stem), root=root, record=rel("record"), adapter=load_adapter(rel("adapter")),
                   machine=load_machine(rel("machine")), ground=load_ground(rel("ground")),
                   load_ground=LoadGround.from_dict(g_raw["load_model"]),
                   window={"n_rings": 45, "grout_overpressure_bar": 0.5, **(d.get("window") or {})}, runner=runner,
                   guard={"min_rings": 5, "max_series": 20, **(d.get("guard") or {})}, audit=bool(d.get("audit", True)),
                   quality_checks=bool(d.get("quality_checks", True)), backanalysis=_back(d.get("backanalysis"), root))


def _back(b, root):
    if not b:
        return None
    out = dict(b)
    for k in ("monitoring", "runs"):
        if k not in out:
            raise ValueError(f"backanalysis needs '{k}' (a csv file)")
        out[k] = (root / out[k]).resolve()
    out.setdefault("stiffness_factor", {"log2_scale": [0.0], "factor": [1.0]})
    return out
