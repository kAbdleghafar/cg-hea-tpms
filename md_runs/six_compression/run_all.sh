#!/bin/bash
# usage: LMP="mpirun -np 256 lmp" bash run_all.sh      (run prepare.sh first)
LMP=${LMP:-lmp}; set -e
cd "$(dirname "$0")"
for d in poly_A poly_B poly_C xtal_100 xtal_101 xtal_111; do
  (cd $d && $LMP -in run.in -log log.lammps)
done
