#!/bin/bash
# Calibrate the bond break strain (--break-strain) on a periodic solid in tension: the strain at which the
# solid fails should match the alloy's elongation at fracture. Default material: LPBF Ti-6Al-4V, stress
# relieved (E 110 GPa, yield 1.0 GPa, hardening 3.0 GPa, nu 0.34, elongation ~10 %).
# Usage (repo root): bash examples/meso_fracture_calibrate.sh [WORKDIR]
#   BREAKS="0.10 0.125 0.15 0.175" RES=6 MODE=tension|compression STRAIN=0.25 JOBS=4
#   EXTRA="--rebuild" LMP=/path/to/patched/lmp: LAMMPS with patches/lammps-bpm-hybrid-history.patch
# Then: python3 examples/meso_fracture_calibrate.py WORKDIR
set -e
W=$(realpath -m "${1:-meso_fracture_cal}"); JOBS=${JOBS:-4}; mkdir -p "$W/runs"
BREAKS=${BREAKS:-"0.10 0.125 0.15 0.175"}; RES=${RES:-6}; MODE=${MODE:-tension}; STRAIN=${STRAIN:-0.25}
MAT=${MAT:-"--nu 0.34 --yield-stress 1.0 --hardening 3.0 --E-s 110"}
for b in $BREAKS; do
  d="$W/runs/${MODE}_res${RES}_eb${b}"
  [ -f "$d/in.compress" ] && continue
  python3 meso_tpms.py build --surface solid --cells 1 --periodic --res $RES --erate 1e-4 $MAT \
    --break-strain $b --strain $STRAIN --out-every 0.001 --dump-every 0.05 \
    $( [ "$MODE" = tension ] && echo --tension ) $EXTRA --out "$d" | tail -1
done
cd "$W/runs"
for d in ${MODE}_res${RES}_eb*/; do d=${d%/}; grep -qs "Total wall" $d/log.lammps || echo $d; done \
 | xargs -r -P "$JOBS" -I{} sh -c 'cd {} && ${LMP:-lmp} -in in.compress -log log.lammps -nocite > run.out 2>&1; echo done {}'
