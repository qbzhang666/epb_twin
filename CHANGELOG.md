# Changelog
Versions follow semantic versioning. The standard record has its own version (`epb_twin.schema.SCHEMA_VERSION`);
a record or adapter written for schema 1.x keeps working within 1.x.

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
