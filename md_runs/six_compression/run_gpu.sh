#!/bin/bash
# GPU batch driver (KOKKOS, 1x L4). Skips cases whose *_final.data exists.
source /etc/profile.d/lammps.sh
cd "$(dirname "$0")"
for d in xtal_100 xtal_101 xtal_111 poly_A poly_B poly_C; do
  if [ -f $d/bulk_bcc_TiZrNb_cgn1_matrix_final.data ]; then echo "$(date -Is) $d already done"; continue; fi
  echo "$(date -Is) START $d"
  (cd $d && lmp -k on g 1 -sf kk -pk kokkos neigh full newton off -in run.in -log log.lammps > stdout.txt 2>&1)
  echo "$(date -Is) END $d exit=$?"
done
echo "$(date -Is) BATCH DONE"
