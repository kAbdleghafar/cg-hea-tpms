#!/bin/bash
# xtal-only GPU driver: waits for the in-flight xtal_100 lmp (pid 279872), then runs remaining xtal cases. Skips cases whose *_final.data exists.
source /etc/profile.d/lammps.sh
cd "$(dirname "$0")"
while kill -0 279872 2>/dev/null; do sleep 60; done
echo "$(date -Is) END xtal_100 (original driver lmp exited)"
for d in xtal_100 xtal_101 xtal_111; do
  if [ -f $d/bulk_bcc_TiZrNb_cgn1_matrix_final.data ]; then echo "$(date -Is) $d already done"; continue; fi
  echo "$(date -Is) START $d"
  (cd $d && lmp -k on g 1 -sf kk -pk kokkos neigh full newton off -in run.in -log log.lammps > stdout.txt 2>&1)
  echo "$(date -Is) END $d exit=$?"
done
echo "$(date -Is) BATCH DONE (xtal only; poly cases skipped by request)"
