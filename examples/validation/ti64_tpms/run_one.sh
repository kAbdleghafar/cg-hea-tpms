#!/bin/bash
# Run (or resume) one meso_tpms.py run directory with serial LAMMPS: LMP (default lmp).
# Runs built with --checkpoint resume from their newest restart file (meso_tpms.py resume) and keep only
# the two newest restart files while running. Prints "done DIR" or "FAILED DIR".
# Usage: [LMP=/path/to/patched/lmp] bash run_one.sh DIR      (from anywhere; meso_tpms.py found from here)
d=$(realpath "$1"); LMP=${LMP:-lmp}; here=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$here/../../.." && pwd)
grep -qs "Total wall" "$d/log.lammps" && { echo "done $d"; exit 0; }
prune(){ while sleep 120; do ls "$d"/restart.* 2>/dev/null | sort -t. -k2 -n | head -n -2 | xargs -r rm -f; done; }
if [ -f "$d/in.resume" ]; then prune & pp=$!; fi
if [ -f "$d/in.resume" ] && ls "$d"/restart.* >/dev/null 2>&1; then
  python3 "$repo/meso_tpms.py" resume "$d" --lmp "$LMP" > /dev/null 2>&1
else
  (cd "$d" && $LMP -in in.compress -log log.lammps -nocite > run.out 2>&1)
fi
[ -n "$pp" ] && kill $pp 2>/dev/null
grep -qs "Total wall" "$d/log.lammps" && echo "done $d" || echo "FAILED $d"
