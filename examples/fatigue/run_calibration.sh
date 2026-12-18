#!/bin/bash
# Calibration of fatigue/damage cm EF M to a bulk Coffin-Manson law (FINDINGS.md section 6.1), with
# solid LPBF 316L coupons at R = -1. Needs LAMMPS patched with patches/lammps-bpm-hybrid-history.patch.
#   LMP=/path/to/lmp bash examples/fatigue/run_calibration.sh OUTDIR        (about 8 h on 4 cores)
#   python3 examples/fatigue/calibrate_cm.py --target 0.30 -0.5 OUTDIR/* --plot cal.png
# LONG=1 adds the 1,200-cycle lattice runs and their no-damage controls (about 7 h more), then
#   python3 examples/fatigue/plot_long_runs.py --png long.png a:L71=OUTDIR/L71 a:CL71=OUTDIR/CL71 \
#       a:L70=OUTDIR/L70 b:L71s2=OUTDIR/L71s2 b:C71s2=OUTDIR/C71s2
# Round 1 starts from M = 1.2/(-c), EF = eps_f'; rounds 2 and 3 are the (EF, M) calibrate_cm.py proposed.
# The target 0.30 (2N)^-0.5 is illustrative, not a published LPBF 316L law: put the alloy's own values in.
# PUB=1 adds the two rounds against the published LPBF 316L law (Pelegatti et al. 2023; about 5 h more):
#   python3 examples/fatigue/calibrate_cm.py --target 0.66849 -0.5965 OUTDIR/p2_* --plot pub.png
# (fit each packing on its own: OUTDIR/p2_* and OUTDIR/p2s2_*; see FINDINGS.md section 6.1).
# PUB=1 LONG=1 also runs the lattice with the calibrated published law (Q*, about 11 h more), then
#   python3 examples/fatigue/plot_long_runs.py --png long_pub.png a:Q71=OUTDIR/Q71 a:CL71=OUTDIR/CL71 \
#       a:Q70=OUTDIR/Q70 b:Q71s2=OUTDIR/Q71s2 b:C71s2=OUTDIR/C71s2 b:Q70s2=OUTDIR/Q70s2
set -e
OUT=${1:-calibration_runs}; LMP=${LMP:-lmp}; HERE=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$OUT"
CPN="--surface solid --res 5 --erate 1e-3 --nu 0.30 --E-s 176 --rho-s 7.9 --yield-stress 0.480 \
     --hardening 2.50 --yield-scatter 0.5 --break-strain 0.35 --break-tension-only --rebuild \
     --packing rcp --periodic --cells 1 --fatigue --fatigue-r -1 --fatigue-dump none"   # 500 particles
b() { n=$1; shift; python3 "$HERE/meso_tpms.py" build $CPN "$@" --out "$OUT/$n" > /dev/null; echo "$OUT/$n"; }
{
  b ctrl_820 --fatigue-smax 820 --fatigue-cycles 300                    # no damage: no collapse
  for s in 680 750 820 900; do
    b r1_$s --fatigue-smax $s --fatigue-cycles 1200 --fatigue-damage cm 0.3 2.4
    b r2_$s --fatigue-smax $s --fatigue-cycles 1200 --fatigue-damage cm 0.26 2.45
    b r3_$s --fatigue-smax $s --fatigue-cycles 1200 --fatigue-damage cm 0.28 2.45
  done
  for s in 750 820 900; do                                               # a second packing (scatter)
    b r3s2_$s --fatigue-smax $s --fatigue-cycles 800 --fatigue-damage cm 0.28 2.45 --packing-seed 2 --seed 2
  done
  # the calibrated law in the gyroid sheet lattice (0.30, R = 0.1), and no-damage controls
  LAT="--surface gyroid --phase sheet --density 0.300 --res 10 --erate 3e-4 --fatigue-r 0.1 --fatigue-dump peak"
  for s in 68 70 71 72; do b K$s $LAT --fatigue-smax $s --fatigue-cycles 400 --fatigue-damage cm 0.28 2.45; done
  for s in 71 72; do b C$s $LAT --fatigue-smax $s --fatigue-cycles 150; done
  if [ "${PUB:-0}" = 1 ]; then                     # published LPBF 316L law: eps_f' 0.66849, c -0.5965
    i=0; for s in 680 750 820 900; do              # round 1 = recipe, round 2 = calibrated
      n1=(1600 1200 800 400); n2=(1300 800 500 300)
      b p1_$s --fatigue-smax $s --fatigue-cycles ${n1[$i]} --fatigue-damage cm 0.62 2.03
      b p2_$s --fatigue-smax $s --fatigue-cycles ${n2[$i]} --fatigue-damage cm 0.552 2.0
      if [ $s != 680 ]; then
        b p1s2_$s --fatigue-smax $s --fatigue-cycles ${n1[$i]} --fatigue-damage cm 0.62 2.03 --packing-seed 2 --seed 2
        b p2s2_$s --fatigue-smax $s --fatigue-cycles ${n2[$i]} --fatigue-damage cm 0.552 2.0 --packing-seed 2 --seed 2
      fi; i=$((i+1))
    done
  fi
  if [ "${LONG:-0}" = 1 ]; then                    # long runs to a simulated life (about 7 h more)
    b L71 $LAT --fatigue-smax 71 --fatigue-cycles 1200 --fatigue-damage cm 0.28 2.45
    b L70 $LAT --fatigue-smax 70 --fatigue-cycles 1200 --fatigue-damage cm 0.28 2.45
    b CL71 $LAT --fatigue-smax 71 --fatigue-cycles 700
    b L71s2 $LAT --fatigue-smax 71 --fatigue-cycles 1200 --fatigue-damage cm 0.28 2.45 --packing-seed 2 --seed 2
    b C71s2 $LAT --fatigue-smax 71 --fatigue-cycles 300 --packing-seed 2 --seed 2
    if [ "${PUB:-0}" = 1 ]; then                   # the same cells with the published-law calibration
      for s in 71 70; do
        b Q$s $LAT --fatigue-smax $s --fatigue-cycles 1200 --fatigue-damage cm 0.552 2.0
        b Q${s}s2 $LAT --fatigue-smax $s --fatigue-cycles 1200 --fatigue-damage cm 0.552 2.0 --packing-seed 2 --seed 2
      done
    fi
  fi
} > "$OUT/dirs.txt"
run() { cd "$1" && $LMP -in in.fatigue -log log.lammps -nocite > out 2>&1; }
export -f run; export LMP
xargs -P 4 -I{} bash -c 'run {}' < "$OUT/dirs.txt"
