#!/bin/bash
# Unpack the structures and check the potential is in place. Run once, in this folder.
set -e
cd "$(dirname "$0")"
for d in poly_A poly_B poly_C xtal_100 xtal_101 xtal_111; do
  [ -f $d/bulk_bcc_TiZrNb_cgn1_matrix.data ] || xz -dk $d/bulk_bcc_TiZrNb_cgn1_matrix.data.xz
done
[ -f W_Mo_Nb_Zr_Ti_Ta.adp.alloy ] || echo "Copy your W_Mo_Nb_Zr_Ti_Ta.adp.alloy (Starikov ADP) into $(pwd) before running."
echo "ready"
