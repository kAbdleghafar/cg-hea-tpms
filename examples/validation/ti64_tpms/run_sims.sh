#!/bin/bash
# Mesoscale runs for the Ti-6Al-4V TPMS validation (set A, README.md): periodic single cells of sheet gyroid
# and sheet primitive at the PRINTED densities of geometry_A.csv, plus the periodic solid, to 15 % strain.
# Nominal bulk LPBF Ti-6Al-4V (stress relieved): E 110 GPa, yield 1.0 GPa, hardening 3.0 GPa, nu 0.34.
# The lattice curve scales with the bulk curve (examples/meso_predict.py), so a better bulk curve can be
# applied afterwards without new runs. Res 20 for the thin walls (printed density <= 0.25), 14 otherwise;
# the solid at res 10 (periodic solids are resolution-independent). About 6-8 h on 4 cores.
# Usage (repo root): bash examples/validation/ti64_tpms/run_sims.sh [WORKDIR]; JOBS=4; re-run resumes.
#   With LAMMPS patched by patches/lammps-bpm-hybrid-history.patch: EXTRA="--rebuild --checkpoint 0.01"
#   LMP=/path/to/patched/lmp bash ... -- interrupted runs then continue from their last checkpoint.
# Then: python3 examples/validation/ti64_tpms/compare.py WORKDIR
set -e
R=$(cd "$(dirname "$0")" && pwd)
W=$(realpath -m "${1:-ti64_validation}"); JOBS=${JOBS:-4}; mkdir -p "$W/runs"
b(){ name=$1 surf=$2 phase=$3 rho=$4 res=$5
  [ -f "$W/runs/$name/in.compress" ] && return
  python3 meso_tpms.py build --surface $surf --phase $phase --density $rho --cells 1 --periodic --res $res \
    --erate 1e-4 --nu 0.34 --yield-stress 1.0 --hardening 3.0 --E-s 110 --strain 0.15 --out-every 0.0001 \
    --dump-every 0.01 $EXTRA --out "$W/runs/$name" | tail -1; }
b G15 gyroid sheet 0.2457 20;    b G30 gyroid sheet 0.4262 14;    b G45 gyroid sheet 0.5894 14
b P15 primitive sheet 0.2023 20; b P30 primitive sheet 0.3924 14; b P45 primitive sheet 0.5577 14
b solid solid network 1.0 10
cd "$W/runs"                                            # serial lmp per run, largest first
for d in */; do d=${d%/}; grep -qs "Total wall" $d/log.lammps || echo "$(python3 -c "import json;m=json.load(open('$d/meso.json'));print(m['n_particles']*m['steps'])") $d"; done \
 | sort -rn | awk '{print $2}' \
 | xargs -r -P "$JOBS" -I{} bash "$R/run_one.sh" {}
