#!/bin/bash
# Hardening test on the primitive network rho 0.5 (4 runs, ~2 h on 4 cores): is its collapse near 10 % strain
# set by the solid's yield or by its hardening relative to yield? Swaps H/sigma_y between the two alloys of
# examples/meso_proof_hires.sh (L runs, H/E_s 0.038: H/sigma_y 9.9 for yield 0.004, 3.7 for yield 0.010):
#   y004_H015: sigma_y/E_s 0.004, H/E_s 0.015  -> H/sigma_y ~4 (like the strong alloy)
#   y010_H095: sigma_y/E_s 0.010, H/E_s 0.095  -> H/sigma_y ~10 (like the weak alloy)
# Res 14 to 15 %, nu 0.37, erate 1e-4, periodic; solids at res 10.
# Usage (repo root): bash examples/meso_proof_hardening.sh [WORKDIR]; JOBS=4 sets parallel runs; re-run resumes.
# Then: python3 examples/meso_proof_hardening_analyze.py WORKDIR HIRES_WORKDIR
set -e
W=$(realpath -m "${1:-meso_proof_hardening}"); JOBS=${JOBS:-4}; mkdir -p "$W/runs"
declare -A YS=([y004_H015]=0.4 [y010_H095]=1.0)
declare -A H=([y004_H015]=1.52 [y010_H095]=9.5)
declare -A G=([primN50]="primitive network 0.5" [solid]="solid network 1.0")
b(){ m=$1 g=$2 res=$3; set -- ${G[$g]}
  [ -f "$W/runs/${m}__${g}/in.compress" ] && return
  python3 meso_tpms.py build --surface $1 --phase $2 --density $3 --cells 1 --periodic --res $res --erate 1e-4 \
    --nu 0.37 --yield-stress ${YS[$m]} --hardening ${H[$m]} --E-s 100 --strain 0.15 --out-every 0.0001 \
    --dump-every 0.01 --out "$W/runs/${m}__${g}" | tail -1; }
for m in y004_H015 y010_H095; do b $m primN50 14; b $m solid 10; done
cd "$W/runs"                                            # serial lmp per run, largest first
for d in */; do d=${d%/}; grep -qs "Total wall" $d/log.lammps || echo "$(python3 -c "import json;m=json.load(open('$d/meso.json'));print(m['n_particles']*m['steps'])") $d"; done \
 | sort -rn | awk '{print $2}' \
 | xargs -r -P "$JOBS" -I{} sh -c 'cd {} && lmp -in in.compress -log log.lammps -nocite > run.out 2>&1; echo done {}'
