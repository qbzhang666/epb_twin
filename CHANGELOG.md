# Changelog
Versions follow semantic versioning. The standard record has its own version (`epb_twin.schema.SCHEMA_VERSION`);
a record or adapter written for schema 1.x keeps working within 1.x.

## 0.3.0 (6 Dec 2026, DOI 10.5281/zenodo.24879748)
- Quality checks in the tools (`quality_checks` in the project file, default on; `Toolset(..., checks=False)` or
  `EPB_TWIN_CHECKS=0` switches them off): pressures above three times the window median, rings entered twice under the
  same revision, soil thicker than the cover, a frozen face-pressure logger, thrust below a tenth of the median. Flags
  in `normalise_record`, `list_windows`, `build_window` and `decompose_loads`; a window with missing rings is refused
  with the rings named.
- Seeded wrong values (`epb_twin.errors`, six kinds) on top of the formatting errors (`make_variant(..., wrong_value=)`).
- Benchmark sets `data` (the basic tasks with one wrong value each; outcomes correct, stopped, flagged, silent) and
  `back` (gap-support back-analysis); `bench --set data|back` and `--checks on|off`.
- Back-analysis tools `monitoring_points` and `predict_settlement` (`epb_twin.backanalysis`), offered to agents and
  MCP clients when the project file has a `backanalysis` section; the synthetic demo writes four monitoring points and
  runs at three gap supports.
- `decompose_loads` also returns `meas_noncontact_over_model_face` and `corr_noncontact_face`.
- Bonded-particle model of the disc cutter (`epb_twin.dem`, extra `[dem]`: Kratos DEMApplication 10.4.3, scipy):
  packing, calibration tests (uniaxial compression, direct tension, Brazilian), indentation and linear cutting with
  one or two discs; post-processing against the CSM model; the case tables and a Slurm script of the paper; result
  summaries of the paper's 33 runs in `epb_twin/dem/reference` (`python -m epb_twin.dem.post --reference`).
- The tool outputs, quality flags and back-analysis results match the paper's own harness on its record.
- Advance model: `ADV_LINING_LAG` (default 1, as before; 0 lines the ring as it leaves the tail, with the grout pressure
  kept on ground and lining and decaying with `ADV_GROUT_PDECAY_H`), the check of the paper's limitations section.

## 0.2.0 (15 Nov 2026, DOI 10.5281/zenodo.24221314)
- Advance model (`epb_twin.fe.advance`): optional machine actions, all off by default so that 0.1.0 cases reproduce
  exactly. Jack thrust on the newest lined ring (`ADV_JACK_KN`, with `ADV_JACK_BALANCE` or a logged cutterhead contact
  force `ADV_CUT_KN`); shield skin friction (`ADV_SHIELD_MU`, normal force from the shield weight or from the contact
  reaction, `ADV_FRICTION`); a grout annulus that hardens with age (`ADV_GROUT_T`, `ADV_GROUT_E0_MPA`,
  `ADV_GROUT_E_MPA`, `ADV_GROUT_THALF_H`) with optional decay of the injection pressure (`ADV_GROUT_PDECAY_H`,
  `ADV_RING_HOURS`); element stresses for contour plots (`ADV_SAVE_STRESS`, `ADV_SAVE_STRESS_AT`).
- Kratos stage runner (`epb_twin.fe.geo_kratos`): solution-dependent point loads per step (`extra_loads`), used for
  the shield friction.
- Guide to running the agent with a local open-weight model (`docs/LOCAL_MODELS.md`).
- Used for the revised paper "Agentic finite element analysis of shield tunnelling from EPB machine records".

## 0.1.0 (16 Oct 2026, DOI 10.5281/zenodo.23426488)
- Standard per-ring record (schema 1.0), project adapters with unit conversion, normaliser for deviations of form.
- Machine and ground files; finite element advance model (`epb_twin.fe.advance`, Kratos GeoMechanics 10.4, gmsh 4).
- Machine-load model (JSCE thrust terms, CSM disc forces, cutterhead torque terms).
- Six tools with a data guard and an audit log; project file; Slurm and local runners.
- Synthetic demonstration drive; seeded deviations; basic and hard task sets; pass^k benchmark.
- Agents: OpenAI-compatible endpoints (Ollama, vLLM, LM Studio, llama.cpp, hosted), Anthropic API, MCP server, external.
- Adapter examples: generic, logger export in SI sub-units, Chinese headers.
- pandas is needed only by the normaliser: the specs and the FE model import without it (e.g. an HPC Kratos environment).
