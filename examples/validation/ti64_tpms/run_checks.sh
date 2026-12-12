#!/bin/bash
# Follow-up checks of the Ti-6Al-4V validation (run_sims.sh): why do the tests plateau and collapse
# while the periodic single cells keep hardening? Builds (in WORKDIR/runs, next to the run_sims.sh runs):
#   H1_G30           G30 with bulk hardening 1 GPa instead of 3: is the knockdown hardening-independent?
#   B2_G30, B2_P30   2x2x2 periodic blocks: can a band of cells collapse where one cell cannot?
#   R_G30, R_P30     single cells at the blocks' resolution RES_B (default 10; res 14 blocks take ~13 h
#                    each), the like-for-like reference for the blocks
#   F_<case>         the six lattices with bond breaking (--break-strain EB, from
#                    examples/meso_fracture_calibrate.sh); BUILD_F=0 skips them
#   F1_<case>        bond breaking with bulk hardening 1 GPa (G15 left out: its printed density is off)
#   FB_G30, FB_P30   FINITE blocks of NB^3 cells (default 3) at res RES_B, free sides, bonded grips, rate
#                    ERATE_B (default 2e-4 per tau, erate*H ~6e-4), hardening 1 GPa, bond breaking; a frame every
#                    DUMP_B strain (0.002) for animations (examples/meso_animate.py --cracks)
#   F1R_G30, F1R_P30 periodic single cells with the same settings and resolution: the blocks' reference
#                    BUILD_H1F=0 skips the F1, FB and F1R runs (they need patched LAMMPS: --rebuild)
#   T1_G30, T1_G45, T1R_G30, TB_G30  as F1_G30, F1_G45, F1R_G30 and FB_G30, but only stretched bonds break
#                    (--break-tension-only; LAMMPS otherwise breaks compressed bonds too). BUILD_T=0 skips them
#   T1R_G45, T2_G45  G45 tension-only, periodic single cell and 2x2x2 block at res RES_B: does the single
#                    cell collapse early because it repeats one shear band in every cell?
#   T1_P30, T1_P45   the primitives with tension-only breaking (as F1_P30, F1_P45)
#   E15R_*, E20R_*   G30 and G45 cells at res RES_B, tension only, break strain 0.15 and 0.20 instead of EB:
#                    is the break strain, calibrated in uniform tension, too low for walls in bending?
#   W_G30, W_G45     G30 and G45 cells at res RES_B, tension only, with walls at the measured printed
#                    thickness (lower density than weighed): do thinner walls collapse later?
#   FR_G30, FR_G45, FR_P30  as T1R_G30, T1R_G45 and T1_P30 with Coulomb friction 0.5 between broken pieces
#                    (--friction; patched LAMMPS built with the GRANULAR package)
#   SC9_G45, SC9S2_G45, SC18_G45, SC10_G30  2x2x2 periodic blocks at res RES_B, tension only, with a smooth
#                    cell-to-cell density scatter (--density-scatter 0.09 / 0.18 for G45, two seeds at 0.09;
#                    0.10 for G30): do cells that fail one after another spread the collapse?
#   F5_G45, F5SC9_G45  finite 5x5x5 G45 blocks (the 10 mm test cube) at res RES_B, free sides, bonded grips,
#                    tension only, uniform and with density scatter 0.09 (~300,000 particles, ~19 h serial each)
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
if [ "${BUILD_H1F:-1}" = 1 ]; then
  : "${EB:?set EB to the calibrated break strain}"
  b F1_G30 gyroid 0.4262 14 1 --hardening 1.0 --break-strain $EB
  b F1_G45 gyroid 0.5894 14 1 --hardening 1.0 --break-strain $EB
  b F1_P15 primitive 0.2023 20 1 --hardening 1.0 --break-strain $EB
  b F1_P30 primitive 0.3924 14 1 --hardening 1.0 --break-strain $EB
  b F1_P45 primitive 0.5577 14 1 --hardening 1.0 --break-strain $EB
  b F1R_G30 gyroid 0.4262 $RB 1 --hardening 1.0 --break-strain $EB
  b F1R_P30 primitive 0.3924 $RB 1 --hardening 1.0 --break-strain $EB
  fb(){ name=$1 surf=$2 rho=$3; shift 3
    [ -f "$W/runs/$name/in.compress" ] && return
    python3 meso_tpms.py build --surface $surf --phase sheet --density $rho --cells ${NB:-3} --res $RB \
      --erate ${ERATE_B:-2e-4} $MAT --strain 0.15 --out-every 0.0005 --dump-every ${DUMP_B:-0.002} --hardening 1.0 \
      --break-strain $EB "$@" $EXTRA --out "$W/runs/$name" | tail -1; }
  fb FB_G30 gyroid 0.4262
  fb FB_P30 primitive 0.3924
  if [ "${BUILD_T:-1}" = 1 ]; then
    b T1_G30 gyroid 0.4262 14 1 --hardening 1.0 --break-strain $EB --break-tension-only
    b T1_G45 gyroid 0.5894 14 1 --hardening 1.0 --break-strain $EB --break-tension-only
    b T1R_G30 gyroid 0.4262 $RB 1 --hardening 1.0 --break-strain $EB --break-tension-only
    fb TB_G30 gyroid 0.4262 --break-tension-only
    b T1R_G45 gyroid 0.5894 $RB 1 --hardening 1.0 --break-strain $EB --break-tension-only
    b T2_G45 gyroid 0.5894 $RB 2 --hardening 1.0 --break-strain $EB --break-tension-only
    b T1_P30 primitive 0.3924 14 1 --hardening 1.0 --break-strain $EB --break-tension-only
    b T1_P45 primitive 0.5577 14 1 --hardening 1.0 --break-strain $EB --break-tension-only
    for e in 0.15 0.20; do t=${e#0.}      # break-strain sensitivity: E15R_*, E20R_*
      b E${t}R_G30 gyroid 0.4262 $RB 1 --hardening 1.0 --break-strain $e --break-tension-only
      b E${t}R_G45 gyroid 0.5894 $RB 1 --hardening 1.0 --break-strain $e --break-tension-only
    done
    # walls at the measured printed thickness (geometry_A.csv) instead of the weighed density:
    # density from the design wall-density pairs, linear between them (G30 0.234 mm, G45 0.351 mm)
    b W_G30 gyroid 0.3277 $RB 1 --hardening 1.0 --break-strain $EB --break-tension-only
    b W_G45 gyroid 0.4751 $RB 1 --hardening 1.0 --break-strain $EB --break-tension-only
    # Coulomb friction 0.5 between broken pieces (LAMMPS with GRANULAR) instead of frictionless contact
    b FR_G30 gyroid 0.4262 $RB 1 --hardening 1.0 --break-strain $EB --break-tension-only --friction 0.5
    b FR_G45 gyroid 0.5894 $RB 1 --hardening 1.0 --break-strain $EB --break-tension-only --friction 0.5
    b FR_P30 primitive 0.3924 14 1 --hardening 1.0 --break-strain $EB --break-tension-only --friction 0.5
    # cell-to-cell density scatter (--density-scatter, measured wall SD: G45 9 %, G30 10 %), 2x2x2 periodic
    SC="--hardening 1.0 --break-strain $EB --break-tension-only --scatter-length 0.5"
    b SC9_G45 gyroid 0.5894 $RB 2 $SC --density-scatter 0.09 --seed 1
    b SC9S2_G45 gyroid 0.5894 $RB 2 $SC --density-scatter 0.09 --seed 2
    b SC18_G45 gyroid 0.5894 $RB 2 $SC --density-scatter 0.18 --seed 1
    b SC10_G30 gyroid 0.4262 $RB 2 $SC --density-scatter 0.10 --seed 1
    # finite 5x5x5 G45 blocks (10 mm, the test cube) at res RES_B: uniform and with density scatter 0.09
    NB=5 DUMP_B=0.005 fb F5_G45 gyroid 0.5894 --break-tension-only
    NB=5 DUMP_B=0.005 fb F5SC9_G45 gyroid 0.5894 --break-tension-only --density-scatter 0.09 --scatter-length 0.5 --seed 1
  fi
fi
[ "$MODE" = build ] && exit 0
cd "$W/runs"                                            # serial lmp per run, largest first
for d in H1_* B2_* R_* F_* F1_* F1R_* FB_* T1_* T1R_* TB_* T2_* E*R_* W_* FR_* SC* F5*; do [ -d "$d" ] || continue; grep -qs "Total wall" $d/log.lammps || echo "$(python3 -c "import json;m=json.load(open('$d/meso.json'));print(m['n_particles']*m['steps'])") $d"; done \
 | sort -rn | awk '{print $2}' \
 | xargs -r -P "$JOBS" -I{} bash "$R/run_one.sh" {}
