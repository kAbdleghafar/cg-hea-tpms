# Six MD compression runs: Ti43.75Zr28.125Nb28.125, polycrystals vs single crystals

Made with this repository (`cg_hea_tpms.py`, atomistic, n = 1). Ti/Zr/Nb are assigned at random
(43.75 / 28.125 / 28.125 at.%, seed 101) on Atomsk BCC templates.

| Folder | Structure |
|---|---|
| `poly_A`, `poly_B`, `poly_C` | Atomsk Voronoi polycrystals, 30 nm cube, 9 random grains each; `atomsk_grains.txt` = exact grain positions and orientations (also `examples/polycrystal/grains_30nm_A/B/C.txt`) |
| `xtal_100` | single crystal, x = [100], y = [010], z = [001], ~22 nm |
| `xtal_101` | single crystal, x = [101], y = [010], z = [-101], ~22 nm |
| `xtal_111` | single crystal, x = [111], y = [-110], z = [-1-12], ~22 nm |

Polycrystals: `atomsk --polycrystal BCC_Ti.xsf atomsk_grains.txt raw.lmp -wrap`, then
`examples/remove_doubles.py raw.lmp final.lmp 2.0` (Atomsk's `-rmd 2.0` rule). Single crystals:
`atomsk --create bcc 3.3065 Ti orient <x> <y> <z> -duplicate ...`. Seed lattice a = 3.3065 Å (pure
Ti); the alloy starts at about +6 GPa, which the first minimization removes.

## Protocol (`run.in`, identical in every folder, 1 fs timestep)

1. Minimization with box relaxation (`box/relax aniso 0`; etol 1e-10, ftol 1e-6 eV/Å, ≤ 5000 iterations).
2. 10 ps NPT at 300 K and 0 bar (aniso; Tdamp 0.1 ps, Pdamp 1 ps). Writes `*_equilibrated.data/.restart`.
3. 5 % compression along x at 10⁸ s⁻¹ (`fix deform erate -1e-4`, 500,000 steps); y, z at 0 bar, 300 K.
   Writes `*_stress_strain.txt` (strain, stress in GPa, compression positive), `*_final.data`, and a
   trajectory every 2,000 steps in stage 2 and every 50,000 steps in stage 3.

## Cases (estimated core-hours at 3.2 µs/atom-step, measured on one core; your cluster may be faster)

```
  case            atoms   box                           core-h
  poly_A      1,472,662  30.00 x 30.00 x 30.00 nm     668
  poly_B      1,472,675  30.00 x 30.00 x 30.00 nm     668
  poly_C      1,472,568  30.00 x 30.00 x 30.00 nm     668
  xtal_100      601,526  22.15 x 22.15 x 22.15 nm     273
  xtal_101      592,012  21.98 x 22.15 x 21.98 nm     268
  xtal_111      586,278  22.05 x 21.98 x 21.87 nm     266
  total about 2,810 core-hours
```

## Running

The interatomic potential is included: `W_Mo_Nb_Zr_Ti_Ta.adp.alloy` (Starikov ADP for W-Mo-Nb-Zr-Ti-Ta,
rcut 6.2 Å; pair_style adp, MANYBODY package; sha256 5600ecb0…b5af). Every `run.in` reads it as
`../W_Mo_Nb_Zr_Ti_Ta.adp.alloy`.

Check with this potential (one force evaluation on the as-built structures, before minimization):

| case | pressure (bar) | PE (eV/atom) |
|---|---|---|
| poly_A | 59,612.6 | -5.91965 |
| poly_B | 59,585.0 | -5.91965 |
| poly_C | 59,525.9 | -5.91979 |
| xtal_100 | 66,597.9 | -5.96441 |
| xtal_101 | 66,695.4 | -5.96432 |
| xtal_111 | 66,607.4 | -5.96456 |

```bash
bash prepare.sh                                   # unpacks the .data.xz structures
LMP="mpirun -np 256 lmp" bash run_all.sh          # or one job per folder: cd poly_A && mpirun ... lmp -in run.in
python3 ../../cg_hea_tpms.py --analyze */*_stress_strain.txt --fit-window 0 0.01
```

0 K single-crystal moduli of this potential for reference: E[100] 42.6, E[101] 84.6, E[111] 126.0 GPa.
