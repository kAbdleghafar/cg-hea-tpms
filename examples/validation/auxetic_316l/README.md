# Validation from an XCT scan: 316L 3D re-entrant (auxetic) lattice

Source: *Experiments and Numerical Modeling of Dynamic Compressive Response in Auxetic Lattices 3D
Printed from 316L Stainless Steel*, Zenodo record 21704689, CC BY 4.0. The scan and test files are
not copied here. Download them from Zenodo (the 3DINVH XCT volume is 2.8 GB).

The model is built straight from the XCT scan of the printed 3DINVH specimen, which is a 3D
re-entrant honeycomb. It is then compressed like the quasi-static test. No property is fitted to
the lattice test. The 316L bulk values are assumed: E 190 GPa, ν 0.3, σ_y 500 MPa, linear
hardening 1.1 GPa. Bonds do not break.

## Files

| File | Content |
|---|---|
| `prep_scan.py` | XCT raw volume (11.5 µm) to a 23 µm NumPy image: block mean, largest piece, crop, end plates cut flat. |
| `stl_vox.py` | Voxelizes the designed base shape (`3DINVH_baseShape.stl`) and measures strut thickness. |
| `inner_nu.py` | Poisson's ratio of the inner region from a run's `tpms.dump`, as a bulk fit and as a DIC-like face window. |
| `compare.py` | Model against the quasi-static test: stress–strain and Poisson's ratio. Writes `figures/auxetic_compare.png` and `.csv`. |

## Steps

```bash
python3 prep_scan.py 3DINVH_11d5um_8bit_1363x1476x1392.raw scan_23um.npy
python3 ../../../meso_tpms.py build --voxels scan_23um.npy --voxel-size 23 --voxel-order yzx --res 4 \
    --nu 0.3 --E-s 190 --yield-stress 0.5 --hardening 1.1 --rebuild \
    --erate 2e-4 --strain 0.15 --out-every 0.0005 --dump-every 0.005 --checkpoint 0.01 --out scan_res4
(cd scan_res4 && mpirun -np 2 lmp -in in.compress -log log.lammps)
python3 inner_nu.py scan_res4/tpms.dump > scan_res4/nu.txt
python3 compare.py ZENODO_DIR scan=scan_res4
```

The scan is loaded along its y axis (the end plates), so `--voxel-order yzx` turns it into model z.
The model has 296,817 particles, ρ 0.384, and ran in 4.3 h on 2 MPI ranks.

**Resolution check:** a 4.6 mm cube from the interior, elastic. E* is 5.6 / 5.9 / 5.9 GPa at
`--res` 4 / 6 / 8, so `--res 4` (FCC cubic cells of 0.25 mm) is converged for stiffness.

## Results (scan model, `--res 4`)

![comparison](figures/auxetic_compare.png)

![compression of the scan model](figures/compression_scan_res4.gif)

Animation (`figures/compression_scan_res4.mp4`, `.gif`): particles coloured by OVITO's atomic shear
strain (0–0.2), with the model curve drawn live against the test mean. Rendered with
`examples/meso_render_ovito.py RUN --stress-scale 190000 --vmax 0.2 --reference test.csv --gif`.

| Strain | Model (MPa) | Test (MPa, mean ± SD) | Model ν (inner, x / y) | Test ν |
|---|---|---|---|---|
| 2 % | 56 | 46 ± 7 | −0.004 / −0.003 | −0.08 |
| 4 % | 63 | 59 ± 3 | −0.004 / −0.002 | −0.04 |
| 6 % | 67 | 66 ± 3 | −0.003 / −0.002 | −0.03 |
| 10 % | 62 | 78 ± 4 | −0.006 / −0.003 | −0.03 |
| 15 % | 61 | 86 ± 4 | −0.009 / −0.005 | −0.03 |

- **Stress up to 6 %:** within the test scatter. Below 2 % the test is soft and concave, which looks
  like seating and machine compliance; its strain is not corrected.
- **After 6 %:** the test keeps hardening, but the model softens slightly. The model collapses
  layer by layer: at 15 % three slabs carry 25–31 % local strain while the slabs next to the
  grips carry 2–7 %.
- **Poisson's ratio:** the model is only barely auxetic (−0.003 to −0.009), against −0.03 to
  −0.05 in the test after 4 %. The test scatter is large (SD about 0.07), but the mean difference
  is a factor of 5–10.

## The as-designed geometry

To separate the printed geometry from the model's own kinematics, the designed base shape was
voxelized (`stl_vox.py`, 40 µm), scaled 1.18× to the printed size (`--voxel-size 47.2`), and run
to 6 % with the same settings and `--res 4` (267,871 particles, ρ 0.331 against 0.384 for the scan).

| Strain | Design (MPa) | Scan (MPa) | Test (MPa) | Design ν (x / y) | Scan ν (x / y) | Test ν |
|---|---|---|---|---|---|---|
| 1 % | 39 | 50 | 22 ± 13 | −0.064 / −0.062 | −0.008 / −0.004 | −0.12 |
| 2 % | 43 | 56 | 46 ± 7 | −0.032 / −0.029 | −0.004 / −0.003 | −0.08 |
| 4 % | 48 | 63 | 59 ± 3 | −0.019 / −0.016 | −0.004 / −0.002 | −0.04 |
| 6 % | 49 | 67 | 66 ± 3 | −0.014 / −0.011 | −0.003 / −0.002 | −0.03 |

- **Stress:** the design is 25–30 % below the test after 2 %. *Most of this gap is resolution, not
  geometry:* at `--res 4` the thin designed struts are under-filled (ρ 0.331 against 0.352 in the
  voxel image), and at `--res 6` the design matches the test. See
  [Resolution](#resolution-design-and-scan-at---res-6).
- **Poisson's ratio:** the design is clearly auxetic at the start (−0.07 to −0.08 at 0.5 %, the
  test's −0.12 at 1 % has a large scatter), so the bonded-particle model can produce the hinge
  rotation. The scan model loses most of it, so the printed geometry, as imaged and thresholded
  at 23 µm, is what removes it. Joints thickened by the print, or by blurring and the threshold,
  are the likely cause.
- **Both decay too fast:** by 4–6 % the design is at −0.01 to −0.02 against the test's −0.03 to
  −0.04. Once the joints yield, the model rotates them less than the real lattice. The struts are
  only 2–3 particles thick at `--res 4`, but `--res 6` gives the same ν, so the fast decay is not
  a resolution effect.

## Threshold sweep: thickness or shape?

The scan's grey values have an air peak at about 88 and a metal peak at about 170. The halfway
value, 129, puts the surface where it is. `prep_scan.py` uses 124 only to find the largest piece
and crop; the model build then thresholds with Otsu's method, which gives 128 for this image, so
the scan model above has its surfaces where they are (about 1 µm outward). Two thinner versions were built with `--threshold`, run to
4 % strain:

| Threshold | Surfaces moved (per side) | ρ | Stress at 2 / 4 % (MPa) | ν at 1 % / 2 % inner strain (x / y) |
|---|---|---|---|---|
| 128 (scan, Otsu) | +1 µm | 0.384 | 56 / 63 | −0.008 / −0.004, −0.004 / −0.003 |
| 145 | −17 µm | 0.342 | 44 / 50 | −0.031 / −0.034, −0.023 / −0.024 |
| 155 | −34 µm | 0.304 | 29 / 32 | see below |
| design (`--res 4`) | — | 0.331 | 43 / 48 | −0.064 / −0.062, −0.032 / −0.029 |
| test | — | — | 46 / 59 | −0.12, −0.08 |

![threshold sweep](figures/auxetic_sweep.png)

- **At the same density the scan behaves like the design.** Threshold 145 brings the scan to the
  design's density. Its stress curve and its Poisson's ratio then lie on the design's (bulk ν −0.03
  to −0.02 at 1–2.5 % inner strain). The printed joint shape is not what removes the auxetic
  response in the model; the amount of metal is. *Revised below:* the design at `--res 4` was
  under-filled. At `--res 6` (ρ 0.358) it is about 20 % stronger than threshold 145 (ρ 0.342) and
  twice as auxetic at 1 % (−0.066 against −0.032), so the shape may matter after all.
- **ν is very sensitive to wall thickness.** Moving every surface by about 20 µm takes it from
  −0.025 to −0.003.
- **Threshold 155 is not usable for ν:** its thinned end layers next to the grips collapse first
  (5–7 % local strain against 1–2 % in the middle), so the inner region strains only 1.1 % and the
  ratio of two small strains is noisy.
- **What this leaves:** at its true thickness the model is stiff in the joints compared with the
  real lattice. At design thickness it is auxetic but too weak. One explanation that fits both:
  part of the imaged wall does not carry bending. Partly fused powder on the surface counts as
  metal in the XCT but adds little stiffness, and 17 µm per side is about half a powder grain.
  Then the struts would be effectively thinner, and the strength would come from a higher yield
  stress than the assumed 500 MPa. This is a hypothesis; the runs here do not prove it. *Revised
  below:* at `--res 6` the design thickness already gives the test strength with σ_y 500 MPa, so a
  higher yield stress is not needed.

## Resolution: design and scan at `--res 6`

The design and the scan were rebuilt at `--res 6` (FCC cubic cells of 0.167 mm, 3–5 particles
across a strut) and run to 4 %:

- design: 976,178 particles, ρ 0.358, 5.9 h on 2 MPI ranks;
- scan: 991,730 particles, ρ 0.380 (Otsu threshold 128, as at `--res 4`), 4.6 h on 3 MPI ranks.

Stress (MPa):

| Strain | Design `--res 4` | Design `--res 6` | Scan `--res 4` | Scan `--res 6` | Test |
|---|---|---|---|---|---|
| 1 % | 39 | 49 | 50 | 56 | 22 ± 13 |
| 2 % | 43 | 55 | 56 | 61 | 46 ± 7 |
| 4 % | 48 | 61 | 63 | 69 | 59 ± 3 |

Poisson's ratio of the inner region (x / y), interpolated at the same inner axial strain:

| Inner strain | Design `--res 4` | Design `--res 6` | Scan `--res 4` | Scan `--res 6` | Test |
|---|---|---|---|---|---|
| 1.1 % | −0.060 / −0.058 | −0.061 / −0.062 | −0.007 / −0.004 | −0.013 / −0.009 | −0.12 |
| 2.5 % | −0.028 / −0.025 | −0.028 / −0.028 | −0.004 / −0.002 | −0.007 / −0.004 | −0.07 |
| 4.3 % | −0.018 / −0.015 | −0.018 / −0.018 | −0.003 / −0.002 | −0.005 / −0.003 | −0.04 |

![resolution: design and scan](figures/auxetic_resolution.png)

- **Stress is not converged at `--res 4`.** The design gains 25–28 % at `--res 6`, the scan 9–11 %.
  For the design, about 8 % of the gain is metal that `--res 4` leaves out of its thin struts (solid
  fraction of the voxel image 0.352; built ρ 0.331 at `--res 4`, 0.358 at `--res 6`). The rest, and
  all of the scan's gain, is bending of the struts resolved with more particles across them. The
  scan's density already matched its image at `--res 4` (0.384 against 0.380). The elastic check
  above (E* converged at `--res 4`) still holds; the plastic strength converges more slowly.
- **At `--res 6` the design matches the test strength** from 2 % on (55 and 61 MPa against
  46 ± 7 and 59 ± 3). **The scan is now 16 % above the test at 4 %** (69 against 59 ± 3). So the
  match of the `--res 4` scan up to 6 % was partly luck: under-resolved bending offset the extra
  metal of the print.
- **ν hardly changes with resolution.** The design agrees within 0.004 between `--res 4` and 6.
  The scan becomes slightly more auxetic (−0.013 against −0.007 at 1.1 %) but stays 5 times below
  the design and 10 times below the test. Both models lose the auxetic response too fast after
  yield (design −0.018 at 4.3 % against the test's −0.039). That cause is in the model, not in the
  particle size. The likely candidates are the bond plasticity law (linear hardening, no
  rotation-dependent hinge) or the fact that the bonds are central springs, so a joint resists
  bending only through particle packing.
- **What changes in the conclusions:**
  - The scan-against-design difference is real, not a resolution effect. At the same resolution
    the scan is 13 % stronger than the design at 4 % and 5 times less auxetic. The printed extra
    metal, or its location at the joints, is what makes the scan model nearly non-auxetic.
  - The scan geometry with σ_y 500 MPa is now too strong. This supports the powder hypothesis of
    the threshold sweep: part of the imaged metal carries load in the model but not in the real
    lattice. The threshold-145 comparison above used the under-filled `--res 4` design, so it
    is not the clean test; the scan at threshold 145 and `--res 6` would be.

## Hardening: is the softening after 6 % a material effect?

The `--res 4` scan was run again to 15 % with linear hardening 2.5 and 4 GPa instead of 1.1 GPa
(4.7 h each on 2 MPI ranks). Everything else is unchanged.

| Strain | H 1.1 GPa (MPa) | H 2.5 GPa (MPa) | H 4 GPa (MPa) | Test (MPa) |
|---|---|---|---|---|
| 2 % | 56 | 59 | 60 | 46 ± 7 |
| 4 % | 63 | 70 | 76 | 59 ± 3 |
| 6 % | 67 | 78 | 87 | 66 ± 3 |
| 8 % | 66 | 80 | 92 | 72 ± 3 |
| 10 % | 62 | 76 | 90 | 78 ± 4 |
| 15 % | 61 | 72 | 82 | 86 ± 4 |
| Peak | 67 at 6.4 % | 80 at 7.6 % | 92 at 8.4 % | none (keeps rising) |

Local axial strain of the 13 slab gaps along the loading axis at 14.6 % (the end gaps are next to
the grips):

| H | Slab gaps (%) |
|---|---|
| 1.1 GPa | 2 · 7 · 14 · **29** · 12 · 9 · **25** · 16 · **31** · 10 · 7 · **20** · 2 |
| 2.5 GPa | 3 · 8 · 13 · **28** · 14 · 10 · **19** · 16 · **31** · 11 · 8 · **21** · 2 |
| 4 GPa | 3 · 9 · 13 · **27** · 16 · 11 · **15** · 15 · **31** · 11 · 8 · **22** · 3 |

![hardening](figures/auxetic_hardening.png)

- **Hardening raises the level but not the shape.** Every run peaks and then loses 10–11 % of its
  peak; stronger hardening only delays the peak (6.4 → 7.6 → 8.4 %). The test never peaks.
- **The same layers collapse.** At 6 % the slab profile is the same for all three, and at 14.6 %
  the same four slab gaps carry 15–31 %. Stronger hardening spreads the strain a little (the
  25 % gap drops to 15 % at 4 GPa) but does not stop the localisation. Which layers collapse is
  set by the geometry and the model's kinematics, not by the hardening.
- **No single linear hardening fits.** 1.1 GPa matches up to 6 %, 4 GPa matches at 12–15 % but is
  30 % too strong at 6–8 %. And at `--res 6` the scan is already 9–11 % stronger than at `--res 4`,
  so any higher hardening moves the early part further above the test.
- **ν does not change** (−0.004 to −0.016 at all hardenings, against −0.03 to −0.05 in the test).
- **So the softening is a structural instability of the model lattice:** a few layers of
  re-entrant cells fold flat while their neighbours stay nearly elastic. The real lattice spreads
  the deformation over all layers and keeps hardening. A more realistic, saturating hardening
  law (Voce type, not available here) hardens more early and less at large strain than a straight
  line, so it would not stop the collapse either. The open candidates are the same as for
  ν: the bond model's plastic hinges (central springs, no rotation-dependent hinge) and the extra
  metal at the joints in the imaged geometry.
