# Tutorial: lattices from µCT scans and printing defects

This tutorial builds mesoscale specimens from a 3-D image (a µCT scan of a printed lattice)
and adds the typical defects of metal 3-D printing to any geometry:
- walls thinner or thicker than designed;
- rough surfaces;
- internal pores;
- powder grains stuck to the surface.

It uses `meso_tpms.py` (options `--voxels`, `--thickness-offset`, `--roughness`, `--porosity`,
`--powder` and the `voxelize` command) and the module behind them, `meso_geometry.py`.

![defects](meso_defects.png)

## The idea in plain words

**No mesh.** The model fills the solid with small balls on a regular grid and joins neighbours
with springs. To build a part, it only needs to know, for every grid point, "metal or air?".
- **For a designed TPMS:** the equation answers.
- **For a scan:** the grey value of the image at that point answers: bright = metal.
- **For a defect:** the answer for a few points changes. A pore turns a small ball of metal
  points into air. Stuck powder turns a small ball of air points next to the wall into metal.

There are no elements to distort and no mesh to repair, so a messy printed surface costs no
more than a clean one.

**The limit is the grid spacing.** The model can't show anything smaller than the distance
between balls: cell edge / `--res` / √2. For a 1 mm cell:

| `--res` | Spacing | Particles, gyroid network ρ 0.3, 2 × 2 × 2 cells | Enough for |
|---|---|---|---|
| 14 | 51 µm | about 26,000 | stiffness and yield of the design |
| 20 | 35 µm | about 77,000 | pores ≥ 50 µm, wall errors ≥ 35 µm |
| 30 | 24 µm | about 260,000 | roughness and powder of L-PBF parts (15–45 µm powder) |
| 40 | 18 µm | about 610,000 | fine roughness |

The particle count grows as res³, and the run time faster (as res⁴). The model warns when a
defect is smaller than the spacing.

## 0. Requirements

- **Software:** the same as the mesoscale model: numpy, scipy, matplotlib and LAMMPS with the
  BPM package.
- **TIFF stacks:** reading them needs Pillow (`pip install pillow`); `tifffile` is used if
  installed.
- **Units:** all lengths are in µm. They are converted with the cell edge, `--cell-size` in
  metres, or 1 mm if not given.

## 1. Try the pipeline without a scan

`voxelize` writes a designed TPMS as an image. With `--blur` and `--noise` it looks like a CT
scan: soft edges and grainy grey values.

```bash
python3 meso_tpms.py voxelize --surface gyroid --density 0.3 --cells 2 --voxel-size 20 \
    --blur 1 --noise 0.15 --out gyroid_ct.tif
```

```
gyroid_ct.tif: 100 x 100 x 100 voxels (x y z) of 20 µm, solid fraction 0.299; stored z, y, x
```

## 2. Build a specimen from the image

```bash
python3 meso_tpms.py build --voxels gyroid_ct.tif --voxel-size 20 --res 20 --out scan
```

```
scan    77,494 particles    612,146 bonds  rho 0.303  removed 0  steps 46,476  erate*H 0.002
    scan [100, 100, 100] voxels, 20 µm, threshold 122; extent 2.000 x 2.000 x 2.000 cells
```

**What the printed lines mean:**
- **`threshold 122`:** the grey value chosen to separate metal from air, by Otsu's method.
  Give your own with `--threshold`.
- **`rho 0.303`:** the solid fraction the model sees. Compare it with the density you measured
  (weighing or Archimedes). If it is off, adjust `--threshold`; this is the most important
  check for a real scan.
- **`extent`:** the specimen size in cells, image size × voxel size / cell edge.
- **`removed`:** particles in pieces not connected to the rest (loose powder, noise specks).
  They carry no load and are dropped.

**Image formats:**

| Format | Notes |
|---|---|
| `.tif` / `.tiff` | Multi-page stack, one slice per page, slices along z |
| `.npy`, `.npz` | NumPy arrays (the first array of an `.npz`) |
| `.raw` | Needs `--raw-shape Z Y X` and `--raw-dtype`, e.g. `uint16` |

**Other options:**
- **`--voxel-order`:** the axis order of the stored array (default `zyx`). **The load is applied
  along z**, so rotate or reorder the image so the build or loading direction is z.
- **Grey vs binary:** grey images are interpolated between voxels; a binary (segmented) image is
  used as it is.

**A scan is always a block test**, gripped top and bottom with free sides, never a periodic
cell. The particles in the top and bottom 0.6 lattice cells form the grips, so crop the image to
flat ends, without a baseplate or supports.

## 3. Check the import

Build the design at the same resolution and compare. Our run (2 × 2 × 2 gyroid network ρ 0.3,
`--res 20`, 0.6 % strain, `--out-every 0.0002`):

| Specimen | ρ | E / E_s |
|---|---|---|
| Design (`--surface gyroid`) | 0.300 | 0.0491 |
| From the blurred, noisy 20 µm image | 0.303 | 0.0493 |

The image matches the design within 1 % in density and stiffness, and 99.8 % of the particles
are the same ones. A real scan differs from the design. That difference is what you want to
measure, so first make sure the *import* isn't adding one.

## 4. Add defects

Defects work on a designed TPMS and on a scan. The same `--seed` gives the same specimen.

```bash
# walls 20 µm thinner than designed (on every surface)
python3 meso_tpms.py build --surface gyroid --density 0.3 --cells 2 --res 30 --thickness-offset -20 --out thin

# random rough surface: rms height 15 µm, bumps about 60 µm across
python3 meso_tpms.py build --surface gyroid --density 0.3 --cells 2 --res 30 \
    --roughness 15 --roughness-length 60 --seed 1 --out rough

# 2 % internal pores, radius 30 ± 10 µm
python3 meso_tpms.py build --surface gyroid --density 0.3 --cells 2 --res 30 \
    --porosity 0.02 --pore-radius 30 --pore-radius-sd 10 --seed 1 --out pores

# powder grains (radius 17.5 µm, 30 % sunk into the wall) adding 3 % mass
python3 meso_tpms.py build --surface gyroid --density 0.3 --cells 2 --res 30 \
    --powder 0.03 --powder-radius 17.5 --seed 1 --out powder

# all together, on a scan
python3 meso_tpms.py build --voxels part.tif --voxel-size 15 --res 30 \
    --porosity 0.01 --pore-radius 25 --powder 0.02 --seed 3 --out part_defects
```

Each build prints what was done:

```
    defects: sites 77,494 -> surface 77,494 -> pores 75,150 (98 pores, 3.02 %) -> powder 75,150 (0 particles, +0.00 %)
```

**How each defect is made:**

| Option | How it works | Typical L-PBF values |
|---|---|---|
| `--thickness-offset T` | Moves every surface by T (µm, < 0 = thinner), through a lattice estimate of the distance to the surface | ±10–50 µm |
| `--roughness R --roughness-length L` | Adds a smooth random height (rms R, correlation length L) to the same distance, so the surface bulges in and out | R 5–20 µm, L 30–100 µm |
| `--porosity P --pore-radius r [--pore-radius-sd]` | Removes spheres centred in the solid until a fraction P of the solid is gone | P 0.1–2 %, r 5–50 µm |
| `--powder F --powder-radius r [--powder-radius-sd]` | Sticks spheres to the outside of the wall, sunk 30 % into it, until a fraction F of mass is added | F 1–10 %, r 7–25 µm |

**Things to know:**
- **Roughness changes the density a little:** +0.6 to +4.6 % in our tests. Rounded struts gain
  more from bumps than they lose to dents. Compare runs at the density the model reports.
- **Defects are never applied to a fully solid run** (`--surface solid`), which stays the
  defect-free reference for `E*/E_solid`.
- **Order of operations:** surface changes first, then pores, then powder. Pieces cut loose are
  removed afterwards.

## 5. Run and compare

Run LAMMPS in each folder (`cd scan && lmp -in in.compress`) and compare with `analyze`. Add a
solid run with the same `--cells`, `--res` and rate to get E*/E_solid.

```bash
python3 meso_tpms.py build --surface solid --cells 2 --res 20 --out solid
python3 meso_tpms.py analyze design/stress_strain.txt scan*/stress_strain.txt solid/stress_strain.txt --fit 0.002 0.005
```

Our runs (the same image as above, `--res 20`):

| Specimen | ρ | E / E_s | Change of E |
|---|---|---|---|
| Scan | 0.303 | 0.0493 | — |
| Scan + 3 % pores, radius 60 µm | 0.294 | 0.0449 | −9 % |
| Scan, walls 40 µm thinner | 0.191 | 0.0112 | −77 % |

**Reading the result:**
- **Pores cost more stiffness than mass.** 3 % less metal gave 9 % less stiffness.
- **Wall thickness errors are the big one.** Walls 40 µm thinner removed a third of the metal
  and three quarters of the stiffness, because a bending-dominated gyroid's stiffness scales
  about as ρ³.

For a printed 1 mm gyroid, thickness control matters more than porosity.

## 6. A defect study

Loop over values and seeds, then run all folders. Use several seeds because each pore pattern
is random.

```bash
for P in 0 0.005 0.01 0.02 0.04; do for S in 1 2 3; do
  python3 meso_tpms.py build --surface gyroid --density 0.3 --cells 2 --res 20 --periodic \
      --porosity $P --pore-radius 50 --seed $S --strain 0.01 --out study/p${P}_s$S
done; done
ls -d study/*/ | xargs -P 4 -I{} sh -c 'cd {} && lmp -in in.compress -log log.lammps -nocite > run.out'
python3 meso_tpms.py analyze study/*/stress_strain.txt
```

`--periodic` gives an infinite lattice, a cheaper test without edge effects, when you study a
designed geometry. Scans are always blocks.

## 7. Working with a real scan

- **Crop.**
  - Cut the image to the region you want to test, with flat top and bottom faces.
  - Remove the baseplate and supports.
  - Whole cells are easiest to compare with the design.
- **Downsample** if the image is large. A voxel about half the particle spacing is enough,
  e.g. 15 µm voxels for `--res 30` at 1 mm cells. The image is read whole: a 1000³ uint16 scan
  takes 2 GB in memory.
- **Check the threshold.** Compare the reported ρ with the measured density. Partially fused
  powder in the scan is real metal but carries little load, so the scan's density can be higher
  than the load-bearing density.
- **Plan the cost.**
  - Particles ≈ 4 × (extent × res)³ × ρ.
  - Time ≈ 1.5 min per 10⁸ particle-steps on one core.
  - Steps ≈ strain / (rate × 0.0009 × 14 / res) at ν 0.37.
  - Example: a 3 × 3 × 3-cell scan at `--res 30`, ρ 0.3, to 10 % at rate 10⁻³ is about
    870,000 particles × 240,000 steps ≈ 2 × 10¹¹ particle-steps: **about 50 hours on one core.**
  - Runs are serial (see `tutorial_scaling_database.md`), so start with a small piece or
    `--res 20` (about 10 hours for the same scan) and save the fine runs for the final cases.
- **Animate it:** `examples/meso_animate.py RUN` works on scan and defect runs. The title then
  reads "scanned specimen" and "with defects" (see `tutorial_mesoscale_animation.md`).

## Limits

- **Smallest feature:** the model shows features down to one particle spacing; finer roughness
  is averaged out.
- **Powder bonding:** powder grains are fully bonded where they touch the wall. Real sinter
  necks are weaker, so the model over-states their contribution.
- **No microstructure:** no material changes near the surface (α-case, oxygen pick-up), and no
  residual stress or crystal texture. All the metal has the same properties; only
  `--yield-scatter` varies the bond yield strains.
- **Not validated:** these options make the geometry. They haven't yet been compared with
  compression tests of the scanned parts; that is the next validation step.
