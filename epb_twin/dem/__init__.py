"""Bonded-particle model of a disc cutter in weak rock (Kratos DEMApplication), as used in the paper for the disc
share of the cutterhead load. Optional: pip install "epb-twin[dem]".

  pack.py      dense random packing of polydisperse spheres (scipy)
  cut.py       calibration tests (ucs, dtt, bts), indentation (ind) and linear cutting with one or two discs (lcm)
  post.py      forces against the CSM model of epb_twin.loads, cutterhead totals; --reference for the paper's runs
  cases_paper.csv, cases_convergence.csv, run_dem.slurm   the case tables of the paper and a Slurm array script
  reference/   result summaries of the paper's runs (forces per disc, calibration), JSON
"""
