# Tutorial: simulate and animate a mesoscale TPMS compression

This tutorial runs a mesoscale compression of a 3 × 3 × 3 gyroid network block of
Ti43.75Zr28.125Nb28.125 and turns it into a video. The video shows each particle coloured by
its local shear strain, with the stress–strain curve drawn alongside.

<!-- animation: meso_gyroid_3x3x3.gif (added with the finished run) -->

The steps are:

1. Build the specimen and the LAMMPS input (`meso_tpms.py build`).
2. Run LAMMPS.
3. Check the stress–strain curve (`meso_tpms.py analyze`).
4. Render the frames and encode the video (`examples/meso_animate.py`).

## 0. Requirements

- **Python:** numpy, scipy and matplotlib.
- **LAMMPS with the BPM package:** `pip install lammps` has it and installs the `lmp` command.
- **ffmpeg:** used to encode the video, e.g. `apt install ffmpeg`. Without it the script still
  writes the PNG frames.

## 1. Build the specimen

```bash
python3 meso_tpms.py build --surface gyroid --phase network --density 0.5 --cells 3 --res 10 \
    --nu 0.37 --yield-stress 0.67 --hardening 2.5 \
    --E-s 65.75 --rho-s 6.23 --cell-size 1e-3 \
    --erate 1e-3 --strain 0.15 --dump-every 0.0025 --out gyroid3
```

| Option | Value here | Why |
|---|---|---|
| `--surface gyroid --phase network --density 0.5` | gyroid network, 50 % solid | The architecture. Any surface, `network` or `sheet`, and any density work the same way. |
| `--cells 3` | 3 × 3 × 3 TPMS cells | A block large enough for collective deformation bands to form. |
| `--res 10` | 10 FCC lattice cells per TPMS cell | 54,020 particles: about 2.5 particles across the thinnest ligaments. That is enough for a picture and keeps the run near 40 minutes. For converged moduli use `--res 20` (about 8 × more particles). |
| `--nu 0.37` | Poisson ratio of the solid | The MD value for the alloy. |
| `--yield-stress 0.67 --hardening 2.5` | GPa | 0.2 % yield and linear hardening from the bulk compression test (`examples/experiment/`). They are not taken from MD, whose nanocrystal plasticity is unreliable. |
| `--E-s 65.75 --rho-s 6.23 --cell-size 1e-3` | GPa, g/cm³, m | Physical units: stresses in MPa, rate in s⁻¹. |
| `--erate 1e-3 --strain 0.15` | quasi-static rate, 15 % strain | 10⁻³ per wave-transit time is quasi-static (README, *Validation and convergence*). It is about 3,250 s⁻¹ for 1 mm cells. |
| `--dump-every 0.0025` | a frame every 0.25 % strain | 60 frames to 15 %. The default 0.01 gives only 15 frames. |

The output folder contains `meso.json` (all model parameters), `data.tpms` and `in.compress`.

## 2. Run LAMMPS

```bash
cd gyroid3
lmp -in in.compress -log log.lammps          # ~119,000 steps; about 40 min on one core
cd ..
```

`mpirun -np 4 lmp -in in.compress` runs it in parallel. During the run, LAMMPS appends to
`stress_strain.txt` (step, strain, stress in units of E_s) and writes a frame to `tpms.dump`
every 0.25 % strain.

> **Rendering while LAMMPS runs.** The animation script reads whatever is in `tpms.dump`.
> It skips a last frame that is still being written. You can check the look of the early
> frames before the run ends.

## 3. Check the stress–strain curve

```bash
python3 meso_tpms.py analyze gyroid3/stress_strain.txt --fit 0.002 0.01
```

This prints the effective modulus E* (GPa with `--E-s`) fitted between 0.2 % and 1 % strain.

## 4. Render the animation

```bash
python3 examples/meso_animate.py gyroid3 --out gyroid3_anim --gif
```

It writes:
- `gyroid3_anim_frames/f0000.png …`: one 1280 × 720 frame per dump frame.
- `gyroid3_anim.mp4`: H.264 at 12 frames per second, holding the last frame for 2 s.
- `gyroid3_anim.gif`: 800 px wide (with `--gif`).

Rendering takes about 1–2 s per frame for 54,000 particles.

**Options**

| Option | Default | Effect |
|---|---|---|
| `--out PREFIX` | `RUN/anim` | Output prefix. |
| `--vmax` | 0.08 | Top of the strain colour scale. Lower it (e.g. 0.04) to show the onset of yield more clearly. |
| `--az`, `--el` | 38°, 22° | Camera azimuth and elevation (orthographic view, z up). |
| `--marker` | 0.95 | Particle diameter as a fraction of the nearest-neighbour spacing. |
| `--every N` | 1 | Use every N-th dump frame. |
| `--max-frames N` | all | Stop after N frames (a quick test: `--max-frames 3 --frames-only`). |
| `--fps`, `--hold` | 12, 2 s | Video frame rate, and how long the last frame is held. |
| `--title`, `--subtitle` | from `meso.json` | Text lines at the top. |
| `--size W H` | 12.8 7.2 | Figure size in inches at 100 dpi. |
| `--frames-only` | | Write the PNGs only, no ffmpeg. |
| `--gif` | | Also write a GIF. |

## How the picture is made

**Local strain.** For every particle, the script fits the deformation gradient F that best maps
its initial bonds to the current ones. The bonds are its first and second neighbours, within
1.05 a. The least-squares fit is F = (Σ dx dXᵀ)(Σ dX dXᵀ)⁻¹, the same estimator as OVITO's
*atomic strain*. From F it takes:
- the Green–Lagrange strain E = (FᵀF − I)/2;
- its von Mises shear invariant
  η = √(E_xy² + E_xz² + E_yz² + [(E_xx − E_yy)² + (E_yy − E_zz)² + (E_zz − E_xx)²]/6).

η is zero for rigid motion and pure volume change. Interior particles under a uniform
deformation get the exact value (checked in `tests/test_core.py`). Surface particles whose
neighbours lie nearly in one plane get a small regularisation, which keeps F defined.

**Colours.**
- Steel blue means elastic. The bond yield strain of this model is about 0.65 %, so η of a
  few × 10⁻³ is still elastic.
- Yellow, orange and red mark plastic shear above about 3 %.
- Grey particles are the grips (bottom fixed, top moving down).
- Particles further from the viewer are drawn darker.

**Stress panel.** The grey line is the whole curve and the pink line is the part up to the
current frame. Stress is the mean of the two grip forces divided by the nominal footprint of the
block (3 × 3 cells), in MPa when physical units are set.

## Reading the gyroid result

- **Up to about 1 % strain:** the block is elastic. Strain concentrates only at the
  narrowest ligament necks, where η reaches 0.02–0.03 while the rest stays below 0.01.
- **Yield:** the necks yield first. Plastic shear then spreads along the struts that are
  inclined to the loading axis.
- **Hardening:** with 2.5 GPa hardening the stress keeps rising after yield. The deformation
  stays spread over many struts and does not localise in a single crushing layer, as it does
  in a perfectly plastic model (README, *Hardening against the earlier perfectly plastic
  runs*).
- **Limits of the run:** `neigh_modify once yes` (README, *LAMMPS issue and workaround*) means
  that new contacts between struts are not detected. The run is valid until struts touch,
  which is well beyond 15 % for this density. Do not use it for densification.

## Other runs

- **Any other run:** the script works on any `meso_tpms.py build` or `all` run folder, e.g.
  `python3 examples/meso_animate.py meso_all/primitive_sheet_0.50`. It takes the title from
  `meso.json`.
- **Elastic runs:** with no `--yield-*`, strains stay small, so use `--vmax 0.02`.
- **Periodic runs (`--periodic`):** coordinates are wrapped. The local strain uses
  minimum-image bonds, so it is correct. Particles that cross a box face jump to the opposite
  face in the picture.
