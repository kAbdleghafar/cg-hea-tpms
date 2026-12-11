#!/bin/bash
# Follow-up checks of the Ti-6Al-4V validation (run_sims.sh): why do the tests plateau and collapse
# while the periodic single cells keep hardening? Builds (in WORKDIR/runs, next to the run_sims.sh runs):
#   H1_G30           G30 with bulk hardening 1 GPa instead of 3: is the knockdown hardening-independent?
#   B2_G30, B2_P30   2x2x2 periodic blocks: can a band of cells collapse where one cell cannot?
#   R_G30, R_P30     single cells at the blocks' resolution RES_B (default 10; res 14 blocks take ~13 h
#                    each), the like-for-like reference for the blocks
#   F_<case>         the six lattices with bond breaking (--break-strain EB, from
#                    examples/meso_fracture_calibrate.sh); BUILD_F=0 skips them
# Usage (repo root): EB=0.125 bash examples/validation/ti64_tpms/run_checks.sh WORKDIR [build|run]
#   "build" only builds; "run" (default) builds and runs everything not finished, JOBS (4) at a time.
#   EXTRA and LMP as in run_sims.sh (checkpointed runs with patched LAMMPS).
# Then: python3 examples/validation/ti64_tpms/checks.py WORKDIR
set -e
R=$(cd "$(dirname "$0")" && pwd)
W=$(realpath -m "${1:-ti64_validation}"); MODE=${2:-run}; JOBS=${JOBS:-4}; mkdir -p "$W/runs"
MAT="--nu 0.34 --yield-stress 1.0 --E-s 110"
b(){ name=$1 surf=$2 rho=$3 res=$4 cells=$5; shift 5
  [ -f "$W/runs/$name/in.compress" ] && return
  python3 meso_tpms.py build --surface $surf --phase sheet --density $rho --cells $cells --periodic --res $res \
    --erate 1e-4 $MAT --strain 0.15 --out-every 0.0001 --dump-every 0.01 "$@" $EXTRA --out "$W/runs/$name" | tail -1; }
b H1_G30 gyroid 0.4262 14 1 --hardening 1.0
RB=${RES_B:-10}
b B2_G30 gyroid 0.4262 $RB 2 --hardening 3.0
b B2_P30 primitive 0.3924 $RB 2 --hardening 3.0
b R_G30 gyroid 0.4262 $RB 1 --hardening 3.0
b R_P30 primitive 0.3924 $RB 1 --hardening 3.0
if [ "${BUILD_F:-1}" = 1 ]; then
  : "${EB:?set EB to the calibrated break strain}"
  b F_G15 gyroid 0.2457 20 1 --hardening 3.0 --break-strain $EB
  b F_G30 gyroid 0.4262 14 1 --hardening 3.0 --break-strain $EB
  b F_G45 gyroid 0.5894 14 1 --hardening 3.0 --break-strain $EB
  b F_P15 primitive 0.2023 20 1 --hardening 3.0 --break-strain $EB
  b F_P30 primitive 0.3924 14 1 --hardening 3.0 --break-strain $EB
  b F_P45 primitive 0.5577 14 1 --hardening 3.0 --break-strain $EB
fi
[ "$MODE" = build ] && exit 0
cd "$W/runs"                                            # serial lmp per run, largest first
for d in H1_* B2_* R_* F_*; do [ -d "$d" ] || continue; grep -qs "Total wall" $d/log.lammps || echo "$(python3 -c "import json;m=json.load(open('$d/meso.json'));print(m['n_particles']*m['steps'])") $d"; done \
 | sort -rn | awk '{print $2}' \
 | xargs -r -P "$JOBS" -I{} bash "$R/run_one.sh" {}
