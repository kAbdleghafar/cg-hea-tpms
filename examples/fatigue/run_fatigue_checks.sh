#!/bin/bash
# Fatigue checks of meso_fatigue.py / LAMMPS bond keyword fatigue/damage (FINDINGS.md section 6).
# Needs LAMMPS patched with patches/lammps-bpm-hybrid-history.patch (items 9, 10). Usage:
#   LMP=/path/to/lmp bash examples/fatigue/run_fatigue_checks.sh OUTDIR      (about 6 h on 4 cores)
#   python3 meso_fatigue.py analyze OUTDIR/* ; python3 examples/fatigue/make_figure.py OUTDIR
set -e
OUT=${1:-fatigue_runs}; LMP=${LMP:-lmp}; HERE=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$OUT"
# LPBF 316L (as in the earlier cyclic study): E 176 GPa, nu 0.30, yield 480 MPa, hardening 2.5 GPa,
# break strain 0.35 (tension only). Damage: illustrative bulk Coffin-Manson eps_f' = 0.3, c = -0.5 (M = 2).
MAT="--nu 0.30 --E-s 176 --rho-s 7.9 --yield-stress 0.480 --hardening 2.50 --yield-scatter 0.5 \
     --break-strain 0.35 --break-tension-only --rebuild --packing rcp --periodic --cells 1"
LAT="--surface gyroid --phase sheet --density 0.300 --res 10 --erate 3e-4 $MAT"   # 1,201 particles
CPN="--surface solid --res 5 --erate 1e-3 $MAT"                                  # 500 particles
b() { n=$1; shift; python3 "$HERE/meso_tpms.py" build "$@" --out "$OUT/$n" > /dev/null; echo "$OUT/$n"; }
{
  b mono316 $LAT --strain 0.10                                            # reference strength
  # solid coupons, fully reversed (R = -1), cm 0.3 2: life vs plastic strain range (Coffin-Manson check)
  for s in 620 680 750; do b cpn_$s $CPN --fatigue --fatigue-smax $s --fatigue-r -1 --fatigue-cycles 300 \
                              --fatigue-dump none --fatigue-damage cm 0.3 2; done
  # lattice at 68 MPa (0.93 x 73 MPa), R = 0.1: no damage, cm 0.3 2, and the cumulative-slip law
  b L68_ctrl $LAT --fatigue --fatigue-smax 68 --fatigue-cycles 60
  b L68_cm   $LAT --fatigue --fatigue-smax 68 --fatigue-cycles 60 --fatigue-damage cm 0.3 2
  b L68_pcum $LAT --fatigue --fatigue-smax 68 --fatigue-cycles 30 --fatigue-damage pcum 1 1 0.0055
  # accelerated damage (EF 0.1: also 9x less bond ductility, see FINDINGS): load levels
  for s in 71 68 64 60; do b A$s $LAT --fatigue --fatigue-smax $s --fatigue-cycles 80 --fatigue-damage cm 0.1 2; done
} > "$OUT/dirs.txt"
run() { cd "$1" && f=in.fatigue; [ -f $f ] || f=in.compress; $LMP -in $f -log log.lammps -nocite > out 2>&1; }
export -f run; export LMP
xargs -P 4 -I{} bash -c 'run {}' < "$OUT/dirs.txt"
