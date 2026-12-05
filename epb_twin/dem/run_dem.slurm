#!/bin/bash
# Disc cutter in weak rock, bonded-particle model (Kratos DEMApplication 10.4.3, parallel bond). One array task = one
# line of the case table (CASES, default cases_paper.csv: calibration UCS, direct tension, Brazilian, mass scaling;
# linear cutting at 6-22 mm penetration, spacing 70/90/110 mm, speed and embedded-start checks). Copy this file and the
# case table to a run directory, set the account and the Python environment, then:
#   sbatch --array=1-4 run_dem.slurm        (calibration, minutes), then sbatch --array=5-13 run_dem.slurm
# For the particle-size convergence: CASES=cases_convergence.csv sbatch --array=1-20 run_dem.slurm
#SBATCH --job-name=demcut
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -e
HERE="${SLURM_SUBMIT_DIR}"; CASES="${CASES:-cases_paper.csv}"
# source /path/to/venv/bin/activate        # an environment with: pip install "epb-twin[dem]"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OMP_WAIT_POLICY=passive
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$HERE/$CASES")
# calibrated bonds: UCS 15.5 MPa, E 3.5 GPa, direct tension 2.1 MPa
export DEM_PHI=0.58 DEM_E=4.8e9 DEM_EB=4.8e9 DEM_SIGB=3.8e6 DEM_TAUB=7.6e6 DEM_FRICB=30 DEM_MU=0.5 DEM_MUW=0.3
cd "$HERE"; mkdir -p results logs
if [ "$CASES" = "cases_convergence.csv" ]; then
  IFS=, read -r TAG PEN RMIN RMAX DT RHO G LX LY LZ SEED <<< "$LINE"; MODE=lcm
  export DEM_RMIN="$RMIN" DEM_RMAX="$RMAX" DEM_RHO="$RHO" DEM_DT="$DT" DEM_G="$G" DEM_V=0.5 DEM_SPACING=0.09 \
         DEM_LX="$LX" DEM_LY="$LY" DEM_LZ="$LZ" DEM_TWO=0 DEM_START_IN=0 DEM_SEED="${SEED:-1}"
else
  IFS=, read -r TAG MODE PEN SPACING V RHO DT UCSV SIN <<< "$LINE"
  export DEM_RMIN=0.002 DEM_RMAX=0.003 DEM_RHO="$RHO" DEM_DT="$DT" DEM_UCS_V="$UCSV" DEM_SPACING="$SPACING" DEM_V="$V" \
         DEM_LX=0.30 DEM_LY=0.20 DEM_LZ=0.08 DEM_DX=0.12 DEM_TWO=1 DEM_BTS_D=0.08 DEM_BTS_T=0.04 DEM_START_IN="${SIN:-0}"
fi
if [ -f "results/dem_${MODE}_${TAG}.json" ]; then echo "$TAG done"; exit 0; fi
echo "case $TAG ($CASES): $MODE, penetration ${PEN} mm on $(hostname)"
python -u -m epb_twin.dem.cut "$MODE" --tag "$TAG" --pen "$PEN"
