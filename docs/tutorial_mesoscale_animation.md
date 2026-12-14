# Tutorial: simulate and animate a mesoscale TPMS compression

This tutorial runs a mesoscale compression of a 3 × 3 × 3 gyroid network block of
Ti43.75Zr28.125Nb28.125 and turns it into a video. The video shows each particle coloured by
its local shear strain, with the stress–strain curve drawn alongside.

![Gyroid network, 3 × 3 × 3 cells, compressed to 15 %](meso_gyroid_3x3x3.gif)

Full resolution: [meso_gyroid_3x3x3.mp4](meso_gyroid_3x3x3.mp4) (1280 × 720).

The same run rendered with OVITO (ray-traced particles, OVITO's atomic shear strain 0–0.15):
[meso_gyroid_3x3x3_ovito.mp4](meso_gyroid_3x3x3_ovito.mp4), made with

```bash
python3 examples/meso_render_ovito.py gyroid3 --vmax 0.15 --gif \
    --title "Ti-Zr-Nb gyroid network, ρ 0.50, 3 × 3 × 3 cells" --out meso_gyroid_3x3x3_ovito
```

![The same run rendered with OVITO](meso_gyroid_3x3x3_ovito.gif)

## The animation in plain words

**The model.** The lattice is built from about 54,000 tiny balls, each tied to its
neighbours by small springs. The block is squashed slowly from the top.

**The colours.**
- **Blue:** the springs are only stretched a little and would spring back, like a paperclip
  bent slightly.
- **Yellow to red:** the metal has bent permanently, like a paperclip bent too far.
- **Grey:** the top and bottom plates that do the squashing.

**The graph.** How hard we push (up) against how much the block is squashed (across).
- **Steep start:** the block is stiff and still springy (all blue).
- **Bend in the curve at about 100–150 MPa:** permanent bending begins, and yellow and red
  appear.
- **Slow rise after that:** bent metal gets harder to bend further, as a paperclip resists
  more where it was already bent. The block keeps carrying more load instead of collapsing.

**The zig-zag red pattern.** The gyroid is a twisted scaffold. The thin necks where struts
join are the weakest links and give way first. Every cell is the same, so the pattern repeats
through the whole block, and the damage spreads evenly instead of one layer crushing.

**Why it matters for an implant.**
- **The solid alloy is too stiff:** about 66 GPa.
- **The lattice is much softer:** about 12.6 GPa (converged elastic value for this gyroid),
  within the 10–20 GPa usually quoted for cortical bone and well above spongy bone. The
  coarse animation run reads lower (below).
- **Why softer helps:** an implant much stiffer than the bone around it takes the load for
  the bone, and unloaded bone weakens over time.
- **How it fails:** under overload the lattice bends gradually rather than snapping.

**The 14 MPa at the start of the curve.** This is like pushing through honey. The simulation
squashes faster than a real test, which adds a small extra resistance. Subtract about 13 MPa
from the stresses read off the curve to get the behaviour of the metal itself (details under
*Reading the gyroid result*).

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
| `--res 10` | 10 FCC lattice cells per TPMS cell | 54,020 particles: about 2.5 particles across the thinnest ligaments. That is enough for a picture and keeps the run near 50 minutes, but it is not converged: it underestimates the stiffness by about 22 % (below). For numbers use `--res 20` (8 × more particles, about 16 × the run time). |
| `--nu 0.37` | Poisson ratio of the solid | The MD value for the alloy. |
| `--yield-stress 0.67 --hardening 2.5` | GPa | 0.2 % yield and linear hardening from the bulk compression test (`examples/experiment/`). They are not taken from MD, whose nanocrystal plasticity is unreliable. |
| `--E-s 65.75 --rho-s 6.23 --cell-size 1e-3` | GPa, g/cm³, m | Physical units: stresses in MPa, rate in s⁻¹. |
| `--erate 1e-3 --strain 0.15` | quasi-static rate, 15 % strain | 10⁻³ per wave-transit time is quasi-static (README, *Validation and convergence*). It is about 3,250 s⁻¹ for 1 mm cells. |
| `--dump-every 0.0025` | a frame every 0.25 % strain | 60 frames to 15 %. The default 0.01 gives only 15 frames. |

The output folder contains `meso.json` (all model parameters), `data.tpms` and `in.compress`.

## 2. Run LAMMPS

```bash
cd gyroid3
lmp -in in.compress -log log.lammps          # ~119,000 steps; about 50 min on one core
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

Rendering the 60 frames of this run takes about 1 minute (about 1 s per frame for 54,000 particles).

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
| `--layout portrait` | `wide` | 1080 × 1350 (4:5) for social-media feeds such as LinkedIn: lattice on top, curve below, larger text. |
| `--no-values` | | Hide the stress numbers and show only the curve's shape, e.g. for a qualitative run. |
| `--size W H` | from `--layout` | Figure size in inches at 100 dpi. |
| `--frames-only` | | Write the PNGs only, no ffmpeg. |
| `--gif` | | Also write a GIF. |

**A version for LinkedIn or other feeds** (portrait, slower, plain-language text):

```bash
python3 examples/meso_animate.py gyroid3 --out gyroid3_linkedin --layout portrait --fps 10 --hold 3 \
    --title "Gyroid lattice of Ti-Zr-Nb alloy under compression" \
    --subtitle "Mesoscale simulation: 3 × 3 × 3 cells, 50 % solid. Colour shows local shear strain: blue = elastic (springs back), yellow to red = permanently deformed."
```

Publish stress values only from a converged run (`--res 20`); for a `--res 10` run add `--no-values`.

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

The run gives a slope of 0.125 E_s = 8.2 GPa (0.1–0.5 % strain) and a 0.2 % offset yield
of 116 MPa. The stress is 173 MPa at 5 % strain, 198 MPa at 10 % and 207 MPa at 15 %.

**These numbers are too low; use the video for the pattern, not for values.** Elastic runs of
the same 3 × 3 × 3 block (ν 0.37 and 0.25 give the same result) show why:

| Run | E*/E_s | E* (GPa) |
|---|---|---|
| `--res 10`, elastic | 0.150 | 9.9 |
| `--res 14`, elastic | 0.166 | 10.9 |
| `--res 20`, elastic (`examples/meso_results/meso_block_size.csv`) | 0.192 | 12.6 |
| `--res 10`, with plasticity (this run) | 0.125 | 8.2 |

- **Resolution:** with only about 2.5 particles across the thinnest necks, `--res 10`
  misses about 22 % of the stiffness. The iso-level that gives ρ = 0.5 also drifts as the
  grid gets coarser (−0.07 at `--res 10`, +0.01 at `--res 20`), so the struts' shape changes.
- **Early yield:** the necks start to yield within the fitting range, which lowers the slope
  by another 17 %.
- The stresses after yield are probably low by a similar amount. A `--res 20` rerun
  (about 430,000 particles) gives the converged curve.

In the video:

- **Up to about 1 % strain: elastic.** Strain already concentrates at the narrowest ligament
  necks, where η reaches 0.02–0.03. Elsewhere it stays below 0.01.
- **1–3 %: yield.** The necks yield first. The plastic zones grow into zig-zag (chevron) bands
  that follow the gyroid's helical struts. The curve bends over between about 100 and 150 MPa.
- **Beyond 3 %: hardening.** The stress keeps rising with the 2.5 GPa hardening of the solid.
  The bands repeat in every cell, through the whole height, so the deformation stays spread
  over the block. No single layer crushes, as happens in a perfectly plastic model (README,
  *Hardening against the earlier perfectly plastic runs*).
- **Strain levels.** At 15 % strain, 1 % of the particles exceed η = 0.25. The colour scale
  stops at 0.08; the arrow on the colour bar marks that redder means ≥ 0.08. Use
  `--vmax 0.2` to resolve the band cores.
- **Start of the curve.** The stress starts at about 14 MPa, not zero, and the offset does not
  fade: a line fitted over 0.1–0.6 % strain has an intercept of 13 MPa. At step 0 the
  particles are given a linear velocity ramp between the grips (no start-up shock), and the
  damped bonds resist that velocity gradient. This is a viscous stress, about 0.2 % of E_s at
  this rate. It shifts the curve up but does not change the slope (E*). It does add roughly
  13 MPa to the stresses read off the curve, including the yield. A slower `--erate` reduces it.
- **Limits of the run.** `neigh_modify once yes` (README, *LAMMPS issue and workaround*) means
  that new contacts between struts are not detected. Up to 15 % no struts touch in this run.
  Do not use the set-up for densification.

## OVITO-style rendering

`examples/meso_render_ovito.py` renders the same run with OVITO itself, the visualization program
widely used for atomistic and particle simulations. The result looks like an OVITO render:
- ray-traced, shaded spheres with ambient occlusion and shadows (OVITO's Tachyon renderer);
- a white background, a perspective camera, a coordinate tripod and OVITO's colour legend;
- OVITO's own atomic-strain analysis ("Shear Strain") and its Rainbow colour map;
- a small stress-strain inset on the right.

Install the OVITO Python module (free). On a machine without a GPU, also install a software
Vulkan driver:

```
pip install ovito
sudo apt install mesa-vulkan-drivers
```

Render a fracture run (here the 3 × 3 × 3 gyroid G30 block of the Ti-6Al-4V validation):

```
python3 examples/meso_render_ovito.py RUN_DIR --cracks --stress-scale 121351 --out G30 --gif
python3 examples/meso_render_ovito.py RUN_DIR --preview 40      # one frame, to set the view first
```

The steps inside are those you would click together in the OVITO desktop program:

| Step | OVITO modifier | Setting |
|---|---|---|
| Local strain | Atomic strain | reference frame 0, cutoff 1.05 a |
| Colours | Expression selection + Color coding | lattice particles (type 1), Shear Strain, 0 to `--vmax` |
| Grips | Expression selection + Assign color | types 2 and 3, grey |
| Cracks (`--cracks`) | Freeze property + Compute property + Assign color | c_nb at frame 0; magenta when ≥ 1/3 of bonds are lost |
| Loose particles | Expression selection + Delete selected | particles with no bonds left (`--keep-free` keeps them) |

Options:
- `--az`, `--el`, `--fov` and `--zoom` set the view. The camera is fixed on the first frame, so it
  does not follow fragments that fly off.
- `--cmap` sets the colour map: `rainbow`, `viridis`, `hot` or `jet`.
- `--background dark` gives a dark grey background.
- `--no-ao` and a lower `--aa` give faster drafts.
- `--reference CSV` draws a measured curve in the inset (columns `strain` as a fraction and
  `stress_MPa`), labelled by `--reference-label`. For the Ti-6Al-4V validation,
  `examples/validation/ti64_tpms/checks.py WORKDIR` writes the tests, corrected for machine
  compliance, to `WORKDIR/test_corrected/A_*.csv`; copies are in
  `examples/validation/ti64_tpms/figures/test_corrected/`:

  ```
  python3 examples/meso_render_ovito.py RUN_DIR --cracks --stress-scale 121351 \
      --reference examples/validation/ti64_tpms/figures/test_corrected/A_G30.csv \
      --reference-label "test (LPBF Ti-6Al-4V)"
  ```

On 4 CPU cores a 1280 × 720 frame of 46,000 particles takes about 5 s, so a 75-frame video takes
about 7 min.

## Other runs

- **Any other run:** the script works on any `meso_tpms.py build` or `all` run folder, e.g.
  `python3 examples/meso_animate.py meso_all/primitive_sheet_0.50`. It takes the title from
  `meso.json`.
- **Elastic runs:** with no `--yield-*`, strains stay small, so use `--vmax 0.02`.
- **Scans and defect runs:** runs built with `--voxels` or the defect options animate the same
  way. The title reads "scanned specimen" and "with defects" (see `tutorial_scans_defects.md`).
- **Periodic runs (`--periodic`):** coordinates are wrapped. The local strain uses
  minimum-image bonds, so it is correct. Particles that cross a box face jump to the opposite
  face in the picture.

## Related tutorials

- **`tutorial_scans_defects.md`:** specimens from µCT scans, and printing defects (thin walls,
  roughness, pores, stuck powder).
- **`tutorial_scaling_database.md`:** whether one lattice simulation serves many alloys, and how
  to predict a new alloy's lattice curve (`examples/meso_predict.py`).
