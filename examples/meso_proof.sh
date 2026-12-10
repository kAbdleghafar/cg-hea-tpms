#!/bin/bash
# Scaling proof test for the mesoscale model (25 periodic single cells, ~6 h on 4 cores).
#   A: sigma_y/E_s = 0.004 / 0.007 / 0.010 at nu 0.37  -> does the lattice scale with its solid's yield?
#   B: nu = 0.30 / 0.37 / 0.42 at sigma_y/E_s = 0.010  -> how much does nu matter?
# Usage (from the repo root):  bash examples/meso_proof.sh [WORKDIR] ; JOBS=4 sets parallel runs.
# Re-running resumes unfinished runs. Then: python3 examples/meso_proof_analyze.py WORKDIR
set -e
W=$(realpath -m "${1:-meso_proof}"); JOBS=${JOBS:-4}; mkdir -p "$W/runs"
MATS="nu37_y004:0.37:0.4 nu37_y007:0.37:0.7 nu37_y010:0.37:1.0 nu30_y010:0.30:1.0 nu42_y010:0.42:1.0"
GEOS="solid:solid:network:1.0 gyrN50:gyroid:network:0.5 gyrS50:gyroid:sheet:0.5 primN50:primitive:network:0.5 gyrN30:gyroid:network:0.3"
for m in $MATS; do IFS=: read mn nu ys <<<"$m"          # E_s = 100 GPa, so GPa values = 100 x ratio
  for g in $GEOS; do IFS=: read gn surf ph rho <<<"$g"
    [ -f "$W/runs/${mn}__${gn}/in.compress" ] && continue
    python3 meso_tpms.py build --surface $surf --phase $ph --density $rho --cells 1 --periodic --res 14 \
      --nu $nu --yield-stress $ys --hardening 3.8 --E-s 100 --strain 0.05 --out-every 0.0001 \
      --out "$W/runs/${mn}__${gn}" | tail -1
  done
done
cd "$W/runs"                                            # serial lmp per run, largest first
for d in */; do d=${d%/}; grep -qs "Total wall" $d/log.lammps || echo "$(python3 -c "import json;m=json.load(open('$d/meso.json'));print(m['n_particles']*m['steps'])") $d"; done \
 | sort -rn | awk '{print $2}' \
 | xargs -r -P "$JOBS" -I{} sh -c 'cd {} && lmp -in in.compress -log log.lammps -nocite > run.out 2>&1; echo done {}'
