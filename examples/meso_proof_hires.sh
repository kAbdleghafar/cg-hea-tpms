#!/bin/bash
# Follow-up to examples/meso_proof.sh: resolution and large-strain check (16 runs, ~10 h on 4 cores).
#   R: res 20 to 5 %  : gyrN30, primN50 x {nu37_y004, nu37_y010, nu30_y010, nu42_y010}  (vs the res-14 proof runs)
#   L: res 14 to 15 % : gyrN50, primN50, gyrN30 x {nu37_y004, nu37_y010}; solids at res 10 (a periodic solid
#      is resolution-independent: res 10 and res 14 agree within 0.1 %)
# All at erate 1e-4: 5x and 10x faster rates raise the post-yield stress by 4 % and 8-9 %.
# Usage (repo root): bash examples/meso_proof_hires.sh [WORKDIR]; JOBS=4 sets parallel runs; re-run resumes.
# Then: python3 examples/meso_proof_hires_analyze.py WORKDIR PROOF_WORKDIR
set -e
W=$(realpath -m "${1:-meso_proof_hires}"); JOBS=${JOBS:-4}; mkdir -p "$W/runs"
declare -A NU=([nu37_y004]=0.37 [nu37_y010]=0.37 [nu30_y010]=0.30 [nu42_y010]=0.42)
declare -A YS=([nu37_y004]=0.4 [nu37_y010]=1.0 [nu30_y010]=1.0 [nu42_y010]=1.0)
declare -A G=([gyrN50]="gyroid network 0.5" [primN50]="primitive network 0.5" [gyrN30]="gyroid network 0.3" [solid]="solid network 1.0")
b(){ m=$1 g=$2 res=$3 strain=$4 tag=$5; set -- ${G[$g]}
  [ -f "$W/runs/${tag}_${m}__${g}/in.compress" ] && return
  python3 meso_tpms.py build --surface $1 --phase $2 --density $3 --cells 1 --periodic --res $res --erate 1e-4 \
    --nu ${NU[$m]} --yield-stress ${YS[$m]} --hardening 3.8 --E-s 100 --strain $strain --out-every 0.0001 \
    --dump-every 0.05 --out "$W/runs/${tag}_${m}__${g}" | tail -1; }
for m in nu37_y004 nu37_y010 nu30_y010 nu42_y010; do for g in gyrN30 primN50; do b $m $g 20 0.05 R; done; done
for m in nu37_y004 nu37_y010; do for g in gyrN50 primN50 gyrN30; do b $m $g 14 0.15 L; done; b $m solid 10 0.15 L; done
cd "$W/runs"                                            # serial lmp per run, largest first
for d in */; do d=${d%/}; grep -qs "Total wall" $d/log.lammps || echo "$(python3 -c "import json;m=json.load(open('$d/meso.json'));print(m['n_particles']*m['steps'])") $d"; done \
 | sort -rn | awk '{print $2}' \
 | xargs -r -P "$JOBS" -I{} sh -c 'cd {} && lmp -in in.compress -log log.lammps -nocite > run.out 2>&1; echo done {}'
