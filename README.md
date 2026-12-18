# CG-HEA TPMS Builder

Coarse-grained (CG) TPMS lattice models of **FCC and BCC high- and medium-entropy alloys**,
built from **your own atomistic interatomic potential** (EAM/alloy, EAM/FS, ADP or MEAM), with a
graphical interface and a command-line tool.

**Author:** Dr. Khaled Abdelghafar · **License:** MIT

The potential is rescaled with the exact map of Chalamet, Rodney & Shibuta
(*Comput. Mater. Sci.* 228 (2023) 112306): `E_CG(X) = n³·E_AA(X/n)`. A CG run at `T_CG = n³T`
with timestep `n·dt` is the atomistic trajectory of the same structure shrunk by `n`, so
stresses and elastic constants are unchanged and a CG cell of edge `L` behaves exactly like an
atomistic cell of edge `L/n`. Put another way, it is a similarity map onto a *smaller*
atomistic system with the same particle count. It is not a validated equivalent of a larger
all-atom specimen; size effects are those of the `L/n` cell.

![Alloy tab, BCC refractory HEA](docs/gui_alloy_bcc.png)

## Files

| File | Purpose |
|---|---|
| `cg_hea_gui.py` | Graphical interface (Tkinter, no extra install) |
| `cg_hea_tpms.py` | Command line; opens the GUI when run without arguments |
| `cg_hea_core.py` | Engine shared by both: potential rescaling, FCC/BCC lattices, checks, TPMS, LAMMPS inputs |
| `examples/geometry_sweep.py` | Architecture-vs-bulk study: generate a sweep from your structure, then fit E, E/E_bulk and Gibson-Ashby scaling; compare sweeps at different TPMS cell sizes |
| `examples/polycrystal/` | Atomsk recipe for 30 nm and 40 nm BCC polycrystal templates (same grain size), with the exact grain files used |
| `examples/remove_doubles.py` | Fast equivalent of Atomsk's `-rmd` (remove-doubles) for multi-million-atom templates (needs SciPy) |
| `meso_tpms.py` | Mesoscale bonded-particle compression of any TPMS (all surfaces, network or sheet) at quasi-static rates; LAMMPS BPM package |
| `meso_fatigue.py`, `examples/fatigue/` | Fatigue: stress-controlled cycling of a periodic lattice (`meso_tpms.py build --fatigue`), bond fatigue damage (`--fatigue-damage`), per-cycle analysis and S-N plot; the checks of the damage law |
| `meso_geometry.py`, `docs/tutorial_scans_defects.md` | Mesoscale geometry from a voxel image (µCT scan) and defect generators (wall-thickness error, surface roughness, pores, stuck powder), with a tutorial |
| `examples/meso_animate.py`, `docs/tutorial_mesoscale_animation.md` | Animation of a mesoscale run (particles coloured by local shear strain, live stress-strain curve) and a step-by-step tutorial |
| `examples/meso_render_ovito.py` | The same animation rendered by OVITO (ray-traced spheres, ambient occlusion, OVITO's atomic strain and legend) |
| `examples/meso_predict.py` | A new alloy's lattice stress-strain curve from one reference lattice + solid run and the alloy's bulk curve (no new simulation) |
| `examples/meso_proof.sh`, `examples/meso_proof_analyze.py`, `docs/tutorial_scaling_database.md` | Scaling proof test: does a lattice's stress-strain curve scale with its solid's yield and Poisson ratio? |
| `examples/meso_proof_hires.sh`, `examples/meso_proof_hires_analyze.py` | Follow-up check of the scaling result at `--res 20` and to 15 % strain |
| `examples/meso_proof_hardening.sh`, `examples/meso_proof_hardening_analyze.py` | Hardening test: does yield or hardening / yield set the primitive network's collapse? |
| [`FINDINGS.md`](FINDINGS.md) | All findings so far in one place: model checks, Ti-Zr-Nb moduli, scaling, Ti-6Al-4V validation, LAMMPS bugs, open questions |
| `examples/validation/ti64_tpms/` | Open LPBF Ti-6Al-4V TPMS compression data (two Mendeley Data sets, CC BY 4.0) as clean CSVs, for validation |
| `patches/lammps-bpm-hybrid-history.patch` | LAMMPS fix for BPM bond history under `bond_style hybrid` (allows `--rebuild`, `--checkpoint`, MPI), and the bond keywords `break/compression no` (`--break-tension-only`), `break/triax` (`--break-triax`), `volume/r0` (`--poly`) and `fatigue/damage` (`--fatigue-damage`) |
| `examples/meso_summary.py`, `examples/meso_results/` | Summary of a mesoscale campaign (E*/E_s, Gibson–Ashby, figure) and the Ti-Zr-Nb results with the MD comparison |
| `tests/test_core.py` | Unit tests plus FCC/BCC LAMMPS integration tests |
| `docs/` | Screenshots and an example stress-strain plot |
| `LICENSE`, `CITATION.cff` | MIT license; citation metadata ("Cite this repository" on GitHub) |

## Tutorials

| Tutorial | What you learn |
|---|---|
| [`docs/tutorial_mesoscale_animation.md`](docs/tutorial_mesoscale_animation.md) | Run a mesoscale compression of a 3 × 3 × 3 gyroid and turn it into a video; what the colours and the curve mean |
| [`docs/tutorial_scans_defects.md`](docs/tutorial_scans_defects.md) | Build specimens from µCT scans; add thin walls, roughness, pores and stuck powder; check, run and compare |
| [`docs/tutorial_scaling_database.md`](docs/tutorial_scaling_database.md) | Test whether one lattice simulation serves many alloys; predict a new alloy's lattice curve; how this feeds a database |

## Install

```bash
git clone https://github.com/kAbdleghafar/cg-hea-tpms.git
cd cg-hea-tpms
pip install -r requirements.txt        # numpy (+ matplotlib for previews and plots)
```

* **Tkinter** ships with the python.org installers on Windows and macOS. On Debian/Ubuntu,
  install it with `sudo apt install python3-tk`.
* **LAMMPS** (`lmp`) is needed to relax a0, run the checks and run the simulation. Generating
  the input files works without it. It needs `eam/alloy` / `eam/fs` / `adp` (MANYBODY package) or
  `meam` (MEAM package). `pip install lammps` works; on Linux that wheel also needs an MPICH
  runtime (`sudo apt install libmpich12`). The pip `lmp` is a Python wrapper: under `mpirun` it
  may start independent serial copies (the log says "on 1 procs"). For parallel production
  runs, use a native MPI build of LAMMPS and set the GUI's *MPI prefix* (e.g. `mpirun -np 8`).
* **Interatomic potentials are not included.** Use your own, or download one from the NIST
  Interatomic Potentials Repository (https://www.ctcms.nist.gov/potentials/) and follow its
  terms of use.

## Quick start: GUI

```bash
python3 cg_hea_gui.py          # or: python3 cg_hea_tpms.py
```

1. **Potential.** Click **Attach potential file(s)…** and select the file(s) you would use in an
   atomistic LAMMPS run: either one EAM or ADP file, or the MEAM library and parameter file
   together.
   The tool detects the format, validates it, and lists the elements in the file. For MEAM,
   enter the *library element order* from the potential's documentation.
2. **Alloy & lattice.** Choose **FCC** or **BCC**, tick your elements and set the at.%. The GUI
   shows ΔS_conf and whether the alloy counts as an HEA or an MEA. Keep **Relax a0** and
   **Verify** on. **Compare FCC vs BCC** tells you which lattice your potential prefers.
3. **CG & TPMS geometry.** Set the CG level `n`, the box size (in cells or in nm), the
   surface, network or sheet, and a target relative density. **Preview geometry** shows the
   beads before anything is written.
4. **Simulation & output.** Enter the physical T and dt (the CG scaling is applied for you),
   optional uniaxial compression, the LAMMPS executable and the output folder. The optional
   *Advanced* fields override the CG timestep and the thermostat/barostat damping times.

Then press **Generate CG model**. **Run simulation** launches LAMMPS (with an optional MPI
prefix) and streams its log. **Plot stress–strain** reads the compression output. Settings can
be saved and loaded as JSON, and **Copy command line** gives the equivalent CLI call for batch
or HPC runs.

## Quick start: command line

```bash
# FCC Cantor-type alloy with a 2NN-MEAM (library + parameter file)
python3 cg_hea_tpms.py --pair meam --library library.meam --params CoNiCrFeMn.meam \
    --lib-elements Co Ni Cr Fe Mn --elements Fe Ni Co Mn --lattice fcc -n 5 \
    --auto-a0 --verify --surface gyroid --cells 20 --crush

# BCC refractory HEA with an eam/alloy file
python3 cg_hea_tpms.py --pair eam --potential MoNbTaW.eam.alloy --elements Nb Mo Ta W \
    --lattice bcc -n 5 --auto-a0 --verify --compare-phases --surface gyroid --density 0.3

# BCC refractory HEA with an angular-dependent potential, box given in nm
python3 cg_hea_tpms.py --pair adp --potential W_Mo_Nb_Zr_Ti_Ta.adp.alloy \
    --elements Mo Nb Ta Ti W Zr --lattice bcc -n 5 --box-nm 100 --auto-a0 --verify --crush

# re-run settings saved by the GUI (flags given here override the file)
python3 cg_hea_tpms.py --config my_settings.json --cells 30
```

Run `python3 cg_hea_tpms.py --help` for every option. Besides the potential and alloy flags,
these include `--lattice {fcc,bcc}`, `--compare-phases`, `--phase {auto,network,sheet}`,
`--density`, `--min-coord`, `--box-nm`, `--crush-axis`, `--dt-cg`, `--tdamp`, `--pdamp`,
`--config`, `--save-config` and `--gui`. `--phase auto` uses `t > 0` → sheet, otherwise network
`f ≤ 0`. The exit code is 2 when verification fails; no model is written in that case.

## Comparing architectures against your bulk (polycrystal) reference

A TPMS generated by the tool is cut from a **single crystal** loaded along [100]. In elastically
anisotropic alloys that alone changes the stiffness. For example, the low-modulus β alloy
Ti43.75Zr28.125Nb28.125 (Starikov ADP) has Zener A = 3.3, E[100] = 42.6 GPa, E[111] = 126 GPa
and a polycrystal (Hill) modulus of 82.8 GPa. To compare geometries fairly against a simulated
bulk polycrystal, cut them **out of that same polycrystal**:

```bash
# atom types of the data file in --elements order; -n 1 keeps it atomistic, -n 5 scales it to CG
python3 cg_hea_tpms.py --pair adp --potential W_Mo_Nb_Zr_Ti_Ta.adp.alloy --elements Ti Zr Nb \
    --lattice bcc --matrix my_polycrystal.data -n 1 --surface gyroid --density 0.4 \
    --crush --crush-strain 0.03 --strain-rate 1e-3 --outdir gyroid_rho040
python3 cg_hea_tpms.py --analyze */*_stress_strain.txt --fit-window 0.0075 0.025
```

For a whole study, `examples/geometry_sweep.py` builds every surface × density (× seed) from
the same structure, plus the bulk itself, and writes `run_all.sh`. After the runs it fits each
modulus, normalises it by the bulk, and fits `E*/E_bulk = C·ρ^m` per architecture.
`--target 20` reports the density needed for a 20 GPa (bone-like) lattice:

```bash
python3 examples/geometry_sweep.py generate --pair adp --potential W_Mo_Nb_Zr_Ti_Ta.adp.alloy \
    --elements Ti Zr Nb --matrix my_polycrystal.data --outroot sweep \
    --surfaces gyroid diamond primitive iwp --sheet gyroid --densities 0.25 0.35 0.5
cd sweep && LMP="mpirun -np 32 lmp" bash run_all.sh && cd ..
python3 examples/geometry_sweep.py summarize --outroot sweep --target 20
```

Match the sweep to the protocol of your bulk run. For example, for a bulk tensile test along x
at 300 K and 5×10⁷ s⁻¹, fitted between 0 and 1 %, add
`--load tension --axis x --rate 5e-5 --strain 0.012`, and pass `--fit-window 0 0.01` to
`summarize`. (`--load tension|compression` and `--crush-axis` exist in the main CLI and GUI as
well.)

The sweep's defaults are compression to 3 % at 10⁻³ ps⁻¹, two seeds per case, and a fit
between 0.75 % and 2.5 %. They were tested on ~26,000-atom Ti-Zr-Nb gyroids at 300 K:
- The box rings for the first ~0.75 % of strain after the barostat switches to lateral control.
  The ringing is identical in every seed, so averaging doesn't remove it.
- After that the curves are linear to 3 %, the fit gives R² = 0.91–0.96, and seeds agree
  within ~3–5 %.
- A 1 % compression was noise-dominated (R² < 0.7).

Check every stress-strain curve anyway.

### Size effect: the same architectures at two TPMS cell sizes

At a fixed density, strut thickness is a fixed fraction of the cell. For example, gyroid-network
struts are ~0.43 cells thick at ρ = 0.5, and gyroid-sheet walls ~0.18. Small cells therefore
have a large share of surface atoms. To check that E/E_bulk no longer depends on size, run the
same sweep at two cell sizes:

1. Build cubic polycrystals with the same mean grain size, one TPMS cell per box. The recipe
   in `examples/polycrystal/` gives 30 nm (9 grains) and 40 nm (21 grains), using a pure-Ti
   BCC seed (`BCC_Ti.xsf`).
2. Atomsk's `-rmd 2.0` is slow on millions of atoms (over an hour for 1.5 M atoms on 4 cores).
   `examples/remove_doubles.py` applies the same rule in seconds.

```bash
cd examples/polycrystal
atomsk --polycrystal BCC_Ti.xsf polycrystal_30nm.txt raw30.lmp -wrap   # random grains, or
atomsk --polycrystal BCC_Ti.xsf grains_30nm.txt raw30.lmp -wrap        # the exact grains used here
# grains_30nm_A/B/C.txt: three more 9-grain 30 nm polycrystals (statistics over grain sets)
# single crystals with [hkl] along x, e.g. [111]:
#   atomsk --create bcc 3.3065 Ti orient [111] [-110] [-1-12] -duplicate 77 47 27 xtal111.lmp
python3 ../remove_doubles.py raw30.lmp poly30nm.lmp 2.0                # = Atomsk -rmd 2.0
cd ../..
# one sweep per cell size (--periods 1: the TPMS cell is the box), then compare them
python3 examples/geometry_sweep.py generate ... --matrix examples/polycrystal/poly30nm.lmp \
    --matrix-species random --periods 1 --densities 0.4 0.5 0.6 --outroot sweep_30nm
python3 examples/geometry_sweep.py summarize --outroot sweep_30nm sweep_40nm --fit-window 0 0.01
```

The bulk reference can also come from a different template than the lattices, for example a
30 nm bulk for 40 nm cells with the same grain size:
1. Generate the bulk on its own with `--surfaces --sheet` (no lattices).
2. Generate the lattices with `--no-bulk`.
3. Run `summarize --outroot lattices --bulk-root bulk`.

With several `--outroot`s, `summarize` reports each sweep and then a size-effect table. That
table lists E/E_bulk per architecture and density at each cell size, with the spread between
sizes. A spread within the seed-to-seed scatter means the result carries over to larger
lattices.

A template built with another lattice constant can start under a large pressure. For example,
the Ti seed (a = 3.3065 Å) alloyed at random to Ti-Zr-Nb (a ≈ 3.37 Å) starts at +5.3 GPa. The
first minimization therefore relaxes the box as well (`box/relax aniso 0`), before NPT.

Voronoi grain boundaries are cut, not grown, so they start far from equilibrium.
`--anneal-temp T` (CLI, sweep, GUI → Advanced) adds a stage after the first minimization:
1. Heat to T, hold, and cool back. The default durations are 10, 30 and 20 ps; set them with
   `--anneal-times HEAT HOLD COOL`. All of this runs under NPT at 0 bar.
2. Minimize again and write `…_annealed.data`.
3. Continue with equilibration.

This relaxes the boundary structure and energy, but it doesn't change the grain size.

`--matrix` reads an orthogonal LAMMPS data file: atom_style atomic, charge, molecular or full,
as written by LAMMPS, OVITO or Atomsk. Image flags and Velocities are fine. It keeps the atoms
inside the TPMS solid and scales the box by n.
- **Composition:** taken from the file's atom types by default. With
  `--matrix-species random --composition …`, a pure template (for example an Atomsk polycrystal
  of one element) is first alloyed at random. This happens over the whole structure and before
  carving, so the bulk and every lattice of a given seed share exactly the same species on the
  same sites.
- **Non-cubic boxes:** the TPMS unit cells stay cubic. A 30 × 30 × 10 nm box gets 3 × 3 × 1
  cells of 10 nm.
- **Equilibration:** NPT equilibration is anisotropic (`aniso`), which suits textured
  polycrystals. In the GUI the same option is under ③ *Solid to carve the TPMS from*.

`--analyze` fits the apparent Young's modulus of each run, with its relative density. The elastic modulus
is size-independent, so it is the property that transfers best through the CG map.

## Mesoscale model: TPMS blocks at quasi-static rates (`meso_tpms.py`)

The atomistic and exact-CG runs are limited to nanometre cells and MD strain rates
(~10⁸ s⁻¹). `meso_tpms.py` is a continuum-level bonded-particle model. It reaches any cell
size and rates slow enough to be quasi-static.

- **Particles:** the solid of the TPMS block (nx × ny × nz cells, any surface, network or sheet,
  any density) is filled with particles on an FCC lattice, `--res` lattice cells per TPMS cell.
- **Bonds:** central damped springs join first (k₁) and second (k₂ = k₁/4) neighbours
  (`bond_style bpm/spring`; optional breaking with `--break-strain`). With k₂ = k₁/4 the bonded
  material is exactly isotropic, with E = 2.5 k₁/a and Poisson ratio 0.25.
- **Contact:** unbonded particles repel (`pair_style bpm/spring`).
- **Units:** cell edge = 1, solid modulus E_s = 1, solid density = 1. Stresses come out in units
  of E_s. Rates are per wave-transit time τ = L_cell/√(E_s/ρ_s).
- **Test:** the bottom face particles are clamped, the top face particles move down at a constant
  rate, and the sides are free. Each campaign includes a solid block with the same set-up, and
  E*/E_s = E_lattice/E_solid.
- **Requirements:** LAMMPS with the BPM package (`pip install lammps` has it), numpy and scipy.

```bash
python3 meso_tpms.py all --densities 0.4 0.5 0.6 --cells 2 --res 20 --erate 1e-3 --strain 0.012 --out meso_all
(cd meso_all && for d in */; do (cd $d && lmp -in in.compress -log log.lammps); done)
python3 meso_tpms.py analyze meso_all/*/stress_strain.txt --fit 0.002 0.01
python3 examples/meso_summary.py meso_all --md examples/meso_results/md_TiZrNb_40nm.csv --out results
```

**Strain rate in physical units.** For Ti43.75Zr28.125Nb28.125 (E_s ≈ 66 GPa, ρ_s ≈ 6.2 g/cm³,
√(E_s/ρ_s) ≈ 3.2 km/s), a dimensionless rate of 10⁻³ is about 3×10³ s⁻¹ for 1 mm cells. It is
about 3×10⁶ s⁻¹ for 1 µm cells. Once the response no longer changes with rate, it holds for any
slower rate, including laboratory tests.

**Validation and convergence** (`examples/meso_results/convergence.csv`):
- **Solid block:** E = 1.02–1.025 E_s and ν = 0.250–0.253 at resolutions 12–20. The extra 2 %
  comes from the clamped faces.
- **Rate:** from 10⁻³ to 3×10⁻⁴ to 10⁻⁴, E*/E_s changes by ≤ 0.6 % (gyroid network and sheet at
  ρ = 0.5), so 10⁻³ is quasi-static **for the elastic modulus**.
  - After yield it is not. In periodic plastic runs, 5× and 10× faster than 10⁻⁴ raise the
    stress by 4 % and 8–9 % (up to 40 % in the first 0.1 % strain).
  - Use 10⁻⁴ (the `--periodic` default) for yield, plateau and collapse.
- **Resolution:** from 12 to 16 to 20, the network converges within about 1 %. The sheet, with
  its thin walls, is about 2 % below the extrapolated value at `--res 20`.

**Animation.** `examples/meso_animate.py RUN_DIR --gif` renders a run as MP4/GIF: particles
coloured by local von Mises shear strain, with the stress–strain curve alongside. Build with
`--dump-every 0.0025` for a frame every 0.25 % strain. For fracture runs (`--break-strain`),
`--cracks` tints particles violet by the share of bonds they lost and shows the broken share;
`--stress-scale` gives MPa per E_s for runs without units in meso.json.
`examples/meso_render_ovito.py` (similar options) renders the run with OVITO instead, so the video
looks like an OVITO render (`pip install ovito`). Step-by-step:
[docs/tutorial_mesoscale_animation.md](docs/tutorial_mesoscale_animation.md).

**Scans, defects and prediction:**
- **µCT scans:** `--voxels scan.tif --voxel-size 15` builds the specimen from a 3-D image
  instead of a TPMS equation, and `voxelize` writes a designed TPMS as a test image.
- **Printing defects:** `--thickness-offset`, `--roughness`, `--porosity` and `--powder` add
  defects to any geometry ([docs/tutorial_scans_defects.md](docs/tutorial_scans_defects.md)).
- **Prediction:** `examples/meso_predict.py` turns one reference lattice run into another
  alloy's lattice curve
  ([docs/tutorial_scaling_database.md](docs/tutorial_scaling_database.md)).

### Ti-Zr-Nb results (2 × 2 × 2 cells, `--res 20`, rate 10⁻³)

All 7 surfaces as network and sheet at ρ = 0.4, 0.5 and 0.6 (42 specimens of 0.10–0.15 M
particles; `examples/meso_results/meso_moduli.csv`, `meso_gibson_ashby.csv`, `meso_moduli.png`):

| E*/E_s | network ρ 0.4 / 0.5 / 0.6 | m | sheet ρ 0.4 / 0.5 / 0.6 | m |
|---|---|---|---|---|
| Gyroid | 0.119 / 0.194 / 0.289 | 2.19 | 0.145 / 0.211 / 0.292 | 1.73 |
| Diamond | 0.108 / 0.172 / 0.261 | 2.18 | 0.176 / 0.252 / 0.333 | 1.57 |
| Primitive | 0.198 / 0.286 / 0.386 | 1.65 | 0.120 / 0.200 / 0.331 | 2.49 |
| Neovius | 0.074 / 0.213 / 0.385 | 4.09 | 0.198 / 0.277 / 0.368 | 1.53 |
| IWP | 0.182 / 0.257 / 0.344 | 1.57 | 0.172 / 0.260 / 0.358 | 1.81 |
| Fischer–Koch S | 0.115 / 0.182 / 0.272 | 2.13 | 0.149 / 0.222 / 0.316 | 1.85 |
| FRD | 0.110 / 0.192 / 0.301 | 2.48 | 0.190 / 0.282 / 0.382 | 1.79 |

**Comparison with MD** (atomistic, 40 nm cells, E/E_bulk with E_bulk = 65.75 GPa;
`meso_vs_md.csv`). The two agree within ±11 % for all 15 shared cases:

| Architecture | Difference (mesoscale vs MD) |
|---|---|
| Gyroid network | +3 % |
| IWP network | 0 to +3 % |
| Diamond network | +7 to +10 % |
| Primitive network | −8 to −11 % |
| Gyroid sheet | −4 to −7 % |

The model and loading differ, so read these differences with care:
- **Boundaries:** MD uses an infinite periodic lattice with laterally free boundaries; the
  mesoscale model uses a finite block between clamped platens.
- **Poisson ratio:** 0.25 here versus about 0.37 for the alloy.
- **MD-only effects:** MD includes grain anisotropy and the struts' surfaces.

**Caveats:**
- **Specimen faces:** where the faces cut the cell matters in a finite specimen. The Neovius
  network at ρ = 0.4 touches each platen through thin necks only (288 particles, against about
  1,700 for most geometries), hence its steep exponent; the primitive network is affected to a
  lesser degree. Use 3 × 3 × 3 cells or more to reduce face effects.
- **Elastic only by default:** plasticity (below) is opt-in, and breaking is optional.

### Periodic lattices, Poisson ratio and block size (elastic)

Set-up: periodic lattices, 1 cell, `--res 20`, rate 10⁻⁴, five MD geometries at ρ 0.4 / 0.5 / 0.6,
with the solid at ν 0.25 and at ν 0.37 (the alloy's value from MD). Data:
`examples/meso_results/meso_periodic_nu.csv` (E*/E_s, E* in GPa, lattice Poisson ratio,
difference from MD) and `meso_block_size.csv`.

| E*/E_s at ρ 0.4 / 0.5 / 0.6 | Periodic ν 0.25 | Periodic ν 0.37 | MD (40 nm) | ν 0.37 vs MD |
|---|---|---|---|---|
| Gyroid network | 0.115 / 0.188 / 0.281 | 0.117 / 0.192 / 0.287 | 0.116 / 0.189 / 0.282 | +1.5 to +2.0 % |
| Gyroid sheet | 0.155 / 0.225 / 0.308 | 0.156 / 0.227 / 0.312 | 0.150 / 0.227 / 0.313 | −0.5 to +3.7 % |
| Diamond network | 0.106 / 0.169 / 0.253 | 0.104 / 0.166 / 0.250 | 0.101 / 0.159 / 0.238 | +3.3 to +5.1 % |
| IWP network | 0.196 / 0.273 / 0.362 | 0.202 / 0.280 / 0.370 | 0.182 / 0.252 / 0.333 | +11 % |
| Primitive network | 0.198 / 0.289 / 0.389 | 0.206 / 0.300 / 0.403 | 0.223 / 0.322 / 0.419 | −8 to −4 % |

- **Effect of ν on stiffness:** small. Going from ν 0.25 to 0.37 changes E*/E_s by −1.6 % to
  +4.2 %: diamond goes down, the primitive network goes up most. The lattices' own Poisson
  ratio rises by 0.03–0.06.
- **Mesoscale vs MD:** the mean |difference| is 5.3 % at ν 0.25 and 5.0 % at ν 0.37.
  - The primitive network gets closer to MD (−11 → −8 %).
  - The IWP network moves further away (+8 → +11 %).
  - The remaining gaps come from the geometry and from MD-only effects (grains, strut
    surfaces), not from ν.
- **Periodic lattice vs 2 × 2 × 2 block:** the clamped block is stiffer by 2–4 % for the
  gyroid and diamond networks. It is softer by 5–8 % for the gyroid sheet and the IWP network
  (walls and struts cut at the faces), and equal for the primitive network.
- **Block size and face position:**
  - **Gyroid and primitive networks (ρ 0.5):** going from 2 × 2 × 2 to 3 × 3 × 3 cells
    changes E*/E_s by −1.2 % and 0 %.
  - **Neovius network (ρ 0.4):** it is face-sensitive. E*/E_s is 0.074 (2 × 2 × 2), 0.070
    (3 × 3 × 3) and 0.065 (2 × 2 × 2 shifted by half a cell).
  - Prefer the periodic test for lattice moduli.

### Scaling test: can one lattice result serve every alloy?

Step by step, with the prediction tool `examples/meso_predict.py`:
[`docs/tutorial_scaling_database.md`](docs/tutorial_scaling_database.md).

`bash examples/meso_proof.sh WORK` then `python3 examples/meso_proof_analyze.py WORK`.

**Set-up:**
- 25 periodic single cells (`--res 14`), compressed to 5 % strain.
- Five materials: σ_y/E_s 0.004, 0.007 and 0.010 at ν 0.37 (test A); ν 0.30, 0.37 and 0.42 at
  σ_y/E_s 0.010 (test B).
- Five geometries: solid, gyroid network, gyroid sheet and primitive network at ρ 0.5, and a
  gyroid network at ρ 0.3.
- Each lattice is divided by its own solid's stress at the same ε/ε_y, which gives a
  "knockdown" K(ε/ε_y).

![scaling proof](examples/meso_results/proof_collapse.png)

Spread across each test, (max − min)/mean:

| | E*/E_s | K at ε_y | K at 2ε_y | K at 4ε_y |
|---|---|---|---|---|
| **A: yield varied 2.5×** | 0 % (exact) | 0.4–4.2 % | 0.2–5.2 % | 1.9–3.7 % |
| **B: ν 0.30–0.42** | 4.3–8.2 % | 3.2–7.7 % | 1.6–10.4 % | 1.5–10.6 % |

**What the test shows:**
- **Yield scales out.** A lattice's curve is its solid's curve multiplied by a knockdown K that
  depends on the geometry, within about 5 %. The input is therefore the alloy's own bulk
  stress-strain curve.
- **The 0.2 % offset yield does not scale.** Its lattice/solid ratio drifts by up to 11 % in
  bending-dominated lattices. The offset is a fixed strain, so it is a different fraction of ε_y
  for each alloy. Compare lattices at the same ε/ε_y instead.
- **ν stays an input.** Going from ν 0.30 to 0.42 raises E*/E_s by 4–8 %. It also raises the
  primitive network's plateau by about 10 %, and the curve is smooth in ν.
- **The calibration holds outside its fitted range.** Requested σ_y/E_s 0.010 gives a measured
  0.2 %-offset yield of 0.00894 / 0.00876 / 0.00854 at ν 0.30 / 0.37 / 0.42.
- **The measured solid yield is lower than requested.** It is about 4–12 % below the requested
  value, because the yield scatter rounds the knee. Use the measured value.

**Follow-up: higher resolution and larger strain.** Run with `bash examples/meso_proof_hires.sh`
(16 runs). All runs use rate 10⁻⁴: 5× and 10× faster rates raise the post-yield stress by 4 % and
8–9 %.

![high-resolution check](examples/meso_results/proof_hires_check.png)

*Resolution 20 vs 14, to 5 % strain:*
- **The collapse holds.** Spreads at `--res 20`: yield 0.3–5.7 %; ν 2.2–4.6 % for the gyroid
  ρ 0.3 and 3.4–10 % for the primitive network.
- **The primitive network ρ 0.5 is converged.** K moves by +1–2 %, the same for every material.
- **The thin gyroid network ρ 0.3 is not.** K falls by 2–6 % (E*/E_s by up to 7 %). Use
  `--res 20` for thin walls.
- **Solids don't depend on resolution.** Periodic solids at res 10 and res 14 agree within 0.1 %.

*Res 14 to 15 % strain (σ_y/E_s 0.004 vs 0.010):*
- **Gyroid networks (ρ 0.5 and 0.3) scale all the way.** K changes by ≤ 5 % between the two
  alloys up to 15 % strain.
- **The primitive network ρ 0.5 does not.** The stronger alloy peaks at 9.6 % strain and loses
  half its stress by 15 %, a collapse of the cell. The weaker alloy keeps hardening to 15 %.
  - The knockdown scaling holds only up to that collapse.
  - Both runs use H/E_s 0.038, so H/σ_y is 3.7 vs 9.9. The hardening test below shows that this
    ratio, not the yield, decides whether the cell collapses.
  - The σ_y/E_s 0.010 case is the Ti-Zr-Nb alloy of this repository.

**Follow-up: hardening test.** Run with `bash examples/meso_proof_hardening.sh` (4 runs, about
2 h on 4 cores), then `python3 examples/meso_proof_hardening_analyze.py WORKDIR HIRES_WORKDIR`.
It swaps the hardening between the two alloys of the 15 % runs, so yield and H/σ_y change
separately. Primitive network ρ 0.5, res 14, ν 0.37, to 15 %.

![hardening test](examples/meso_results/proof_hardening.png)

| σ_y/E_s | H/E_s (requested) | H/σ_y (measured) | Collapse | Peak strain | Stress at 15 % / peak |
|---|---|---|---|---|---|
| 0.004 | 0.038 | 9.9 | no | – | 1.00 |
| 0.010 | 0.095 | 9.6 | no | – | 1.00 |
| 0.004 | 0.015 | 4.3 | yes | 12.6 % | 0.93 |
| 0.010 | 0.038 | 3.7 | yes | 9.6 % | 0.50 |

H/σ_y is measured on each solid: hardening slope from 5 to 15 % strain over the 0.2 % yield.
- **Hardening relative to yield decides whether the cell collapses.** Both cells with
  H/σ_y ≈ 4 collapse; both with ≈ 10 keep hardening to 15 %. The threshold lies between 4.3 and
  9.6; these runs don't pin it down further.
- **The yield decides when.** At the same low ratio the stronger alloy peaks earlier (9.6 % vs
  12.6 %) and loses stress faster.
- **Before the collapse, K barely depends on hardening.** At strain / ε_y = 4 and 8 the four K
  values agree within about 6 % and 4 %.
- **Ti-Zr-Nb is on the collapsing side.** 670 MPa yield and 2.5 GPa hardening give H/σ_y 3.7.
  Primitive networks of this alloy may collapse near 10 % strain; the gyroid networks did not.

**Limits:**
- Single periodic cells. A multi-cell block allows more collapse modes and may collapse earlier.
- One hardening slope (H/E_s 0.038) in test A, so yield and relative hardening change together
  there. The hardening test separates them for the primitive network only.
- No fracture.

### Scanned geometry (µCT) and printing defects (`meso_geometry.py`)

Step by step, with checks and worked results: [`docs/tutorial_scans_defects.md`](docs/tutorial_scans_defects.md).

The model places particles on lattice sites inside the solid, so geometry and defects need no
mesh. Lengths are in µm and are converted with the cell edge: `--cell-size` in m, 1 mm if not
given. The resolution `--res` sets the particle spacing, which is cell edge / res / √2: 35 µm at
`--res 20`, 18 µm at `--res 40` for a 1 mm cell. A defect smaller than that spacing triggers a
warning because the model can't represent it.

![defects](docs/meso_defects.png)

```bash
# a scan: TIFF stack (slices along z), .npy, .npz or .raw; grey values use Otsu's threshold
python3 meso_tpms.py build --voxels part.tif --voxel-size 15 --cell-size 1e-3 --res 30 --out scan
#   options: --threshold 120, --voxel-order zyx, --raw-shape Z Y X --raw-dtype uint16

# a designed TPMS written as a "scan", to test the pipeline (--blur and --noise mimic CT)
python3 meso_tpms.py voxelize --surface gyroid --density 0.3 --cells 2 --voxel-size 20 \
    --blur 1 --noise 0.15 --out gyroid_ct.tif

# defects on a designed TPMS or on a scan (reproducible with --seed)
python3 meso_tpms.py build --surface gyroid --density 0.3 --cells 2 --res 30 \
    --thickness-offset -20 \
    --roughness 15 --roughness-length 60 \
    --porosity 0.02 --pore-radius 30 --pore-radius-sd 10 \
    --powder 0.03 --powder-radius 17.5 --seed 1 --out defects
```

**What each defect option does:**

| Option | Effect |
|---|---|
| `--thickness-offset` | Moves every wall surface by a fixed amount: a print that comes out thicker or thinner than designed. |
| `--roughness` | A random surface height, given as the rms value and a correlation length. Both offsets act through a lattice estimate of the signed distance to the surface. |
| `--porosity` | Spherical internal pores, up to a set fraction of the solid. |
| `--powder` | Powder spheres sunk 30 % into the outside of the wall, up to a set added mass fraction. |
| `--density-scatter`, `--scatter-length` | TPMS only: the local density varies smoothly as ρ (1 + s·h), with h a unit-rms random field of the given correlation length (cells, default 0.5). Each site is thresholded at the TPMS level of its local density, so it works for wall changes far below one site spacing; the mean density is kept. Uses `--seed`. |

**Checks:**
- A designed gyroid (ρ 0.3), written as a 20 µm image with blur and grey noise and read back,
  matches the designed particles at 99.8 % (ρ 0.303 vs 0.300).
- Pores and powder reach their targets within 0.1 % at `--res 20` and within 0.2 % at `--res 14`.
- Same `--seed`, same specimen.
- Builds without these options are byte-identical to before.

**Notes:**
- A rough surface changes the density a little, by +0.6 to +4.6 % in our tests. Convex walls
  gain more from outward bumps than they lose to dents.
- A scan is always a block between grips, never periodic.
- Defects are never applied to a fully solid reference, so `E*/E_solid` compares a defective
  lattice with the defect-free alloy.
- Pieces left disconnected by pores or roughness are removed, as for any geometry.
- `--thickness-offset` and `--roughness` act in whole sites: below about half a site spacing they do
  nothing, and just above it they remove a whole layer. On a 2 mm G45 cell at `--res 10` (141 µm
  spacing), a roughness of 16 µm changed no site and 32 µm cut the density from 0.59 to 0.46. For
  wall-thickness spreads of a few percent, use `--density-scatter`: s 0.09 with length 0.5 gives
  per-cell densities 0.589 ± 0.039 on a 2×2×2 block.
- These options make the geometry. They haven't yet been validated against compression tests of
  printed parts.

### Validation: LPBF Ti-6Al-4V sheet TPMS in compression (`examples/validation/ti64_tpms/`)

**Test data.** Sheet gyroid and sheet Schwarz primitive, 10 mm cubes at design densities 15, 30
and 45 % (open data, doi:10.17632/hmvg6rhfxj.2, CC BY 4.0). **Model.** Periodic single cells at
the *printed* densities, with nominal bulk LPBF Ti-6Al-4V: E 110 GPa, yield 1.0 GPa, hardening
3 GPa, ν 0.34. The test strain is the crosshead's, so it is corrected for one machine compliance
(0.104 /GPa ≈ 10 µm/kN). That value is fitted from the four specimens with printed density
≥ 0.35, using the model's moduli. Scripts: `run_sims.sh` with `compare.py`, then `run_checks.sh`
with `checks.py` and `hardening_sensitivity.py`.

![Model vs test](examples/validation/ti64_tpms/figures/validation.png)

**Up to the peak (no fracture):**
- Initial slope, after the compliance correction:
  - The model fits the dense specimens: G30 implied 18.1 GPa vs model 18.5 GPa.
  - The thin ones (15 %) are softer than the model: G15 3.6 vs 8.2 GPa, P15 3.0 vs 3.8 GPa.
- 0.2 % offset yield:
  - The model is 10–25 % low for the ρ 0.39–0.59 lattices. Model/test ratio: G30 0.90, G45 0.87,
    P30 0.78, P45 0.85.
  - The model is 25 % low for P15 (0.75).
- G15 is about 2× too strong in the model. Its printed density is inflated by attached powder
  (surface roughness Sa 283 µm against a printed wall of 151 µm). The real load-bearing wall is
  thinner than the density suggests.
- After yield, the model with 3 GPa hardening keeps rising while the tests level off at a
  plateau, then collapse.

**Why the tests collapse and the cells do not: three checks.**

![Checks](examples/validation/ti64_tpms/figures/checks.png)

1. **Bulk hardening sets the trend, not the collapse.**
   - With 0–0.5 GPa instead of 3 GPa the model levels off like the tests. The level at 4–6 %
     strain stays 5–14 % above them for G30, G45 and P45.
   - The knockdown carries a run to another hardening without new runs: a direct 1 GPa run of
     G30 matches K × the 1 GPa bulk curve within 3 % to 10 % strain.
2. **A larger periodic block changes nothing.** A 2×2×2 periodic block matches the single cell
   at the same resolution within 1 % to 15 % strain, for both G30 and P30, with no peak. A
   periodic block can still only form patterns that repeat every two cells. The free sides and
   platens of a finite cube are not modelled.
3. **Fracture of the walls gives the peak and, for the gyroids, the collapse.**
   - Bonds break at ε_c 0.125, calibrated to the ~10 % elongation of LPBF Ti-6Al-4V in tension
     (`examples/meso_fracture_calibrate.sh`).
   - Every lattice now peaks. G30 and P45 peak at about the tests' strain (G30 5.0 % vs 5.3 %);
     G45 peaks earlier (4.0 % vs 7.3 %) and P30 later (7.2 % vs 5.3 %).
   - The peaks are 9–30 % above the tests, which is about what the 3 GPa hardening adds.
   - G45 drops sharply at about 13 % strain (test: 13.5–14 %), and G30 drops in steps from 12 %
     (test: 11.7 %).
   - The primitives fail later than their tests. P45 drops at about 14.8 % vs 6.7 % in the test;
     P30 only softens gradually.
   - Thin walls:
     - P15 matches the test peak (77 vs 72 MPa) but peaks and fails later: 8.6 % and 10.6 % vs
       4.2 % and 5.9 % in the test.
     - G15 stays about 2.6× too strong (138 vs 52 MPa), because of its inflated printed density.
   - Fracture is sensitive to round-off, so the strain at each drop scatters by a few tenths of a
     percent between otherwise identical runs.

**Follow-ups: fracture with 1 GPa hardening, and a finite specimen.**

![Fracture with 1 GPa hardening; finite block vs periodic cell](examples/validation/ti64_tpms/figures/checks_h1.png)

4. **Fracture with 1 GPa hardening brings the peaks to within about 10 % of the tests.**
   - The tension bar with ε_c 0.125 still fails at 10.1 % with 1 GPa (10.0 % with 3 GPa), so
     the fracture calibration carries over.
   - Peak, model vs test: G30 265 vs 243 MPa, G45 431 vs 425, P15 72 vs 72, P30 238 vs 221,
     P45 452 vs 400 MPa.
   - Strain at the peak: the gyroids still peak early (G30 4.1 % vs 5.3 %, G45 3.5 % vs 7.3 %),
     and the primitives late (P15 6.0 % vs 4.2 %, P30 6.1 % vs 5.3 %, P45 7.8 % vs 5.6 %).
   - Collapse (first fall below 90 % of the peak): P30 8.5 % vs 9.1 %. The gyroids collapse too
     early (G30 6.3 % vs 8.9 %, G45 5.4 % vs 12.4 %) and P15 too late (9.5 % vs 5.9 %).
     Item 6 removes most of the G30 gap.
5. **A finite 3×3×3 block with free sides fails the way printed lattices do.**
   - Setup: bonded grips, no periodic boundaries, resolution 10, compared with a periodic cell
     at the same resolution and settings (`FB_*` vs `F1R_*` in `run_checks.sh`).
   - The gyroid breaks along a diagonal shear band. The primitive breaks in a flat band through
     the middle row of cells, which then collapses layer by layer.
   - The free sides lower the peak and bring the collapse forward. Results (strains at the peak,
     and where the stress first falls below 90 % and 70 % of it):

     | | Peak (MPa) | At peak | Below 90 % | Below 70 % |
     |---|---|---|---|---|
     | G30 test | 243 | 5.3 % | 8.9 % | 10.6 % |
     | G30 finite block | 229 | 3.2 % | 4.3 % | 6.5 % |
     | G30 periodic cell | 249 | 5.0 % | 6.4 % | 9.1 % |
     | P30 test | 221 | 5.3 % | 9.1 % | 10.5 % |
     | P30 finite block | 204 | 4.7 % | 7.4 % | 8.7 % |
     | P30 periodic cell | 217 | 6.4 % | 8.9 % | 13.0 % |

   - At resolution 10 the periodic cell matches the test peaks within 2 %; the finite block is
     6–8 % below them.
   - The 10 mm test cubes sit between the two. From their wall thicknesses they hold about 5
     gyroid or 3.5–4 primitive cells across, more than the block, so less of each lies near a free
     side. The bonded grips also hold the ends more firmly than platens with friction.

   | Gyroid G30: diagonal shear band | Primitive P30: layer collapse |
   |---|---|
   | ![G30 finite block](examples/validation/ti64_tpms/figures/fracture_FB_G30_ovito.gif) | ![P30 finite block](examples/validation/ti64_tpms/figures/fracture_FB_P30_ovito.gif) |

   Rendered with OVITO (`examples/meso_render_ovito.py --cracks --reference`). Magenta: particles
   that lost at least a third of their bonds. The inset shows the simulation (red) over the test
   (blue, corrected for machine compliance). MP4 versions are in `figures/` (`*_ovito.mp4`); the earlier
   matplotlib renders, with cracks in violet, are `fracture_FB_G30.mp4` and `fracture_FB_P30.mp4`.
6. **Bonds also broke in compression; `--break-tension-only` stops that.**
   - Upstream LAMMPS `bpm/spring` and `bpm/spring/plastic` break a bond when |strain| > ε_c, so a
     bond shortened by 12.5 % breaks like one stretched by 12.5 %. In compression this removes
     bonds on the inner side of every plastic hinge, where real metal would not crack.
   - The patch adds the bond keyword `break/compression no` (`--break-tension-only`): only
     stretched bonds break. The tension calibration is unchanged (the bar falls to half its peak
     at 9.9 % strain, vs 10.1 % before), so ε_c 0.125 still holds.
   - Gyroids rerun with it, hardening 1 GPa (`T1_*`, `T1R_G30`, `TB_G30` in `run_checks.sh`):

     | | Peak (MPa) | At peak | Below 90 % | Below 70 % | Bonds left at 15 % |
     |---|---|---|---|---|---|
     | G30 test | 243 | 5.3 % | 8.9 % | 10.6 % | |
     | G30 cell, both ways | 265 | 4.1 % | 6.3 % | 10.1 % | 78.6 % |
     | G30 cell, tension only | 273 | 5.5 % | 8.5 % | 10.7 % | 92.3 % |
     | G30 cell res 10, tension only | 254 | 6.0 % | 8.4 % | 10.4 % | 92.4 % |
     | G30 finite block, both ways | 229 | 3.2 % | 4.3 % | 6.5 % | 87.5 % |
     | G30 finite block, tension only | 237 | 4.0 % | 5.2 % | 6.2 % | 94.3 % |
     | G45 test | 425 | 7.3 % | 12.4 % | 14.0 % | |
     | G45 cell, both ways | 431 | 3.5 % | 5.4 % | 12.1 % | 75.5 % |
     | G45 cell, tension only | 444 | 4.9 % | 6.4 % | 8.4 % | 92.2 % |
     | G45 cell res 10, tension only | 436 | 5.2 % | 7.4 % | 9.8 % | 90.4 % |
     | G45 2×2×2 periodic block res 10, tension only | 437 | 5.3 % | 7.5 % | 9.7 % | 90.6 % |

   - G30: the periodic cell now peaks and collapses at the test's strains. Compression breaking
     was the cause of its early collapse.
   - G45: the peak moves later (3.5 % → 4.9 %), but the cell still collapses about 6 % strain
     before the test, with only 1.6 % of bonds broken by 7 %. Damage gathers in a band near the
     top of the cell and along a diagonal.
   - A 2×2×2 periodic G45 block (`T2_G45`, 18,864 particles) follows its single cell
     (`T1R_G45`, same resolution): peak and both collapse strains within 0.1 % strain of the cell's,
     stresses within 2 % of the peak on average (7 % at most, after collapse). So the single cell does
     not collapse early because it repeats one band in every cell; the cause lies in the walls
     themselves. Still open: whether the break strain, calibrated on a thin tension bar, fits
     the bending of thick walls, and how the printed G45 walls differ from the CAD ones.
   - Finite G30 block: the peak rises by 8 MPa, but it still collapses early. Its early collapse
     comes from the free sides, not from compression breaking.
   - Figure: `figures/checks_tension_only.png`; video of the finite block:
     `figures/fracture_TB_G30.mp4`.

   ![Tension-only breaking](examples/validation/ti64_tpms/figures/checks_tension_only.png)

7. **No single break strain fits both gyroids; tension-only breaking does not help the primitives.**
   - G30 and G45 cells at res 10, tension only, hardening 1 GPa, at ε_c 0.15 and 0.20
     (`E15R_*`, `E20R_*`), and P30 and P45 at res 14 with tension-only breaking (`T1_P30`, `T1_P45`):

     | | Peak (MPa) | At peak | Below 90 % | Below 70 % | Bonds left at 15 % |
     |---|---|---|---|---|---|
     | G30 test | 243 | 5.3 % | 8.9 % | 10.6 % | |
     | G30, ε_c 0.125 | 254 | 6.0 % | 8.4 % | 10.4 % | 92.4 % |
     | G30, ε_c 0.15 | 258 | 7.0 % | 10.3 % | 12.5 % | 94.8 % |
     | G30, ε_c 0.20 | 264 | 9.5 % | 13.9 % | > 15 % | 99.1 % |
     | G45 test | 425 | 7.3 % | 12.4 % | 14.0 % | |
     | G45, ε_c 0.125 | 436 | 5.2 % | 7.4 % | 9.8 % | 90.4 % |
     | G45, ε_c 0.15 | 442 | 6.2 % | 9.0 % | 11.5 % | 93.1 % |
     | G45, ε_c 0.20 | 449 | 8.0 % | 13.0 % | > 15 % | 97.6 % |
     | P30 test | 221 | 5.3 % | 9.1 % | 10.5 % | |
     | P30, both ways | 238 | 6.1 % | 8.5 % | 12.8 % | 86.0 % |
     | P30, tension only | 241 | 6.9 % | 10.7 % | 11.8 % | 94.6 % |
     | P45 test (ends at 6.7 %) | 400 | 5.6 % | not reached | not reached | |
     | P45, both ways | 452 | 7.8 % | 11.4 % | 13.4 % | 64.3 % |
     | P45, tension only | 457 | 6.3 % | 9.4 % | 11.2 % | 93.1 % |

   - The break strain moves the collapse, not the peak: from ε_c 0.125 to 0.20 the peak rises
     3–4 %, the collapse moves 4–6 % strain later.
   - Interpolated on the 90 % drop, G30 fits ε_c ≈ 0.13 and G45 fits ε_c ≈ 0.19. At 0.19, G30
     would collapse at about 13 % strain against 8.9 % in the test. So the break strain alone does
     not explain the early G45 collapse.
   - ε_c 0.19 also means an elongation of about 15–16 % in the tension bar (half peak at 9.9 %,
     12.1 % and 16.4 % for ε_c 0.125, 0.15 and 0.20), more than LPBF Ti-6Al-4V usually reaches.
   - The thick G45 wall would need to stretch further before cracking than the thin G30 wall.
     A real size effect in bending would, if anything, favour the thinner wall. The next suspect
     is the printed G45 geometry (wall shape and defects, from µCT).
   - Primitives: tension-only breaking is no better overall. P30 now collapses 1.6 % strain late
     at the 90 % drop (0.6 % early before) and 1.3 % late at the 70 % drop (2.3 % late before).
     After collapse the tension-only P30 carries only about 15 MPa against the test's 105 MPa:
     broken pieces meet through frictionless contact (`pair_style bpm/spring`), so a cracked
     layer slides freely. P45 collapses at 9.4 % instead of 11.4 %; the test stops at 6.7 %,
     so neither can be checked.
   - Figure: `figures/checks_break_strain.png`.

   ![Break strain](examples/validation/ti64_tpms/figures/checks_break_strain.png)

8. **Printed wall thickness and friction do not explain the G45 collapse either.**
   - G30 and G45 cells at res 10, tension only, ε_c 0.125, with walls at the measured printed
     thickness (`W_*`: 0.234 and 0.351 mm, densities 0.328 and 0.475 instead of the weighed 0.426
     and 0.589), and with Coulomb friction 0.5 between broken pieces (`FR_*`, `--friction`); P30
     at res 14 with friction (`FR_P30`):

     | | Peak (MPa) | At peak | Below 90 % | Below 70 % | Stress at 14–15 % |
     |---|---|---|---|---|---|
     | G30 test | 243 | 5.3 % | 8.9 % | 10.6 % | 160 |
     | G30, weighed density | 254 | 6.0 % | 8.4 % | 10.4 % | 120 |
     | G30, measured wall (ρ 0.328) | 150 | 6.0 % | 7.3 % | 11.0 % | 81 |
     | G30, friction 0.5 | 254 | 6.0 % | 8.4 % | 10.3 % | 117 |
     | G45 test | 425 | 7.3 % | 12.4 % | 14.0 % | 296 |
     | G45, weighed density | 436 | 5.2 % | 7.4 % | 9.8 % | 196 |
     | G45, measured wall (ρ 0.475) | 277 | 6.0 % | 9.0 % | 10.1 % | 124 |
     | G45, friction 0.5 | 436 | 5.2 % | 7.4 % | 9.8 % | 191 |
     | P30 test | 221 | 5.3 % | 9.1 % | 10.5 % | 103 |
     | P30, tension only | 241 | 6.9 % | 10.7 % | 11.8 % | 14 |
     | P30, tension only, friction 0.5 | 241 | 6.9 % | 10.7 % | 11.8 % | 15 |

   - **Walls at the measured printed thickness are far too weak.** G30 peaks at 150 MPa and G45 at
     277 against 243 and 425: the material that makes the weighed density exceed the measured wall
     carries load. The thinner G45 wall drops below 90 % later (9.0 % vs 7.4 %) but below 70 % at
     about the same strain (10.1 %), still 4 % strain before the test.
   - **Friction changes nothing that matters.** The curves are identical until bonds break and then
     differ by a few MPa. At 15 % strain, contacts between unbonded particles carry only 3.5–8 % of
     the axial stress, with or without friction: the cracks open rather than press shut, so friction
     has little to act on. The P30 post-collapse level stays at about 15 MPa against the test's 103.
   - **So the G45 early collapse survives every check so far:** a larger periodic block, a higher
     break strain (short of an unrealistic one), tension-only breaking, friction, and thinner walls.
     What remains untested: cell-to-cell variation in a finite cube (in a real 5-cell cube the cells
     do not all fail at once, which spreads the collapse), and a failure strain that depends on the
     stress state (triaxiality) instead of one bond strain.
   - Figure: `figures/checks_geometry_friction.png`.

   ![Geometry and friction](examples/validation/ti64_tpms/figures/checks_geometry_friction.png)

9. **Cell-to-cell density variation makes the collapse earlier, not later.**
   - 2×2×2 periodic blocks at res 10, tension only, ε_c 0.125, with `--density-scatter`: the local
     density varies smoothly (correlation length half a cell), so each cell has its own density.
     Scatter 0.09–0.10 gives a per-cell spread of about ±6–8 %, similar to the measured wall
     spread; 0.18 doubles it. Mean density is unchanged.

     | | Peak (MPa) | At peak | Below 90 % | Below 70 % | Bonds left at 15 % |
     |---|---|---|---|---|---|
     | G30 test | 243 | 5.3 % | 8.9 % | 10.6 % | |
     | G30 single cell, uniform | 254 | 6.0 % | 8.4 % | 10.4 % | 92.4 % |
     | G30 2×2×2, scatter 0.10 | 241 | 5.3 % | 7.4 % | 8.8 % | 93.6 % |
     | G45 test | 425 | 7.3 % | 12.4 % | 14.0 % | |
     | G45 single cell, uniform | 436 | 5.2 % | 7.4 % | 9.8 % | 90.4 % |
     | G45 2×2×2, uniform | 437 | 5.3 % | 7.5 % | 9.7 % | 90.6 % |
     | G45 2×2×2, scatter 0.09 | 427 | 4.7 % | 6.6 % | 8.0 % | 94.0 % |
     | G45 2×2×2, scatter 0.09, seed 2 | 431 | 4.9 % | 6.8 % | 8.4 % | 93.7 % |
     | G45 2×2×2, scatter 0.18 | 420 | 4.1 % | 5.9 % | 7.5 % | 93.6 % |

   - **The collapse comes earlier, and more so with more scatter.** The G45 drop below 70 % moves
     from 9.7 % (uniform) to 8.0–8.4 % (scatter 0.09, two seeds) and 7.5 % (0.18). The peak falls by
     only 1–4 %. G30 moves the same way (70 % drop 10.4 → 8.8 %), away from its test.
   - **Damage is more localised.** Fewer bonds break overall (94 % left against 90.6 % uniform),
     yet the block collapses sooner: failure concentrates where the walls are weakest.
   - **So cell-to-cell variation does not spread the collapse** in a periodic block: the weakest
     region decides. The finite 5×5×5 cube behaves the same way (item 11).
   - Figure: `figures/checks_scatter.png`.

   ![Density scatter](examples/validation/ti64_tpms/figures/checks_scatter.png)

10. **A stress-state dependent break strain fits G45 but not the others.**
    - Idea: G45 wants a break strain of about 0.19 and G30 about 0.13 (item 7). Real metals stretch
      further before cracking in shear or compression than in tension (Johnson–Cook failure loci).
      The patch adds `break/triax D REF` (`--break-triax D REF`): a stretched bond breaks at
      ε_c·exp(−D(η − REF)), η = local dilatation / bond strain (0.5–2.5× ε_c). REF = 0.058 is η at
      failure in the calibration tension bar, which therefore still fails at 9.6 % (9.9 % before).
    - With D = 0 the tension bar and the G30 and G45 cells reproduce the runs without the keyword.
    - D fitted on G45 (6 and 12), then G30, P30 and P45 run blind at D = 12 (res 10 / 14, tension
      only, ε_c 0.125, 1 GPa):

      | | Peak (MPa) | At peak | Below 90 % | Below 70 % | Stress at 14.5 % |
      |---|---|---|---|---|---|
      | G45 test | 425 | 7.3 % | 12.4 % | 14.0 % | 296 |
      | G45, D = 0 | 436 | 5.2 % | 7.5 % | 9.8 % | 191 |
      | G45, D = 6 | 445 | 6.5 % | 9.4 % | 11.6 % | 183 |
      | G45, D = 12 (fitted) | 445 | 7.1 % | 11.9 % | 14.3 % | 293 |
      | G30 test | 243 | 5.3 % | 8.9 % | 10.6 % | 160 |
      | G30, D = 0 | 254 | 6.0 % | 8.4 % | 10.4 % | |
      | G30, D = 12 (blind) | 254 | 5.8 % | 10.4 % | > 15 % | 207 |
      | P30 test | 221 | 5.3 % | 9.1 % | 10.5 % | 103 |
      | P30, D = 0 | 241 | 6.9 % | 10.7 % | 11.8 % | 15 |
      | P30, D = 12 (blind) | 239 | 8.5 % | 12.5 % | > 15 % | 200 |
      | P45 test (ends at 6.7 %) | 400 | 5.6 % | | | |
      | P45, D = 0 | 457 | 6.3 % | 9.4 % | 11.2 % | 92 |
      | P45, D = 12 (blind) | 462 | 9.3 % | 13.6 % | > 15 % | 399 |

    - **G45 is matched almost exactly**: peak strain, both drops and the stress at 14.5 %.
    - **Every blind case gets worse.** G30, P30 and P45 now collapse too late; P45 peaks at 9.3 %
      against 5.6 %. Peaks barely move (within 2 %).
    - **Why:** measured with the same bond volumes, the first cracks in G30 and G45 form at the same
      local state (η ≈ 0, below the tension bar's 0.058). The rule cannot tell the two gyroids
      apart, so whatever delays G45 delays the others too. An earlier OVITO estimate (first
      neighbours only) had suggested G30 cracks in a more tensile state; with the second-neighbour
      bonds included, it does not.
    - **So the G45 late collapse is not a stress-state effect the bond model can see.** The option
      stays available (off by default); calibrating D needs coupons in shear or notched tension, not
      a lattice. A per-particle stress triaxiality from the bond forces would be the next step.
    - Figure: `figures/checks_triax.png`; curves in `figures/triax_curves/`.

    ![Stress-state dependent break strain](examples/validation/ti64_tpms/figures/checks_triax.png)

11. **The finite 5×5×5 cube, the test specimen's size, collapses even earlier.**
    - Built as the 10 mm test cube: 5×5×5 G45 cells, res 10, 294,909 particles, tension-only
      breaking, free sides, bonded grips; uniform and with density scatter 0.09.

      | | Peak (MPa) | At peak | Below 90 % | Below 70 % | Stress at 14.5 % |
      |---|---|---|---|---|---|
      | G45 test | 425 | 7.3 % | 12.4 % | 14.0 % | 293 |
      | G45 periodic 2×2×2, uniform | 437 | 5.3 % | 7.5 % | 9.7 % | 197 |
      | G45 finite 5×5×5, uniform | 425 | 3.8 % | 4.6 % | 4.9 % | 236 |
      | G45 finite 5×5×5, scatter 0.09 | 400 | 3.2 % | 3.9 % | 4.2 % | 232 |

    - **The peak matches the test; the collapse comes 9 % strain early.** The stress drops
      suddenly at 4–5 %.
    - **The clamped grips cause it.** The grips are fixed in all directions, so the end layers
      cannot spread sideways and the strain gathers in the middle. At 4 % mean strain the middle
      layers carry 5.4 %, the layers at the grips 2.9 %. Damage starts in the inner cells of the
      middle layers, not at the free sides.
    - **So block size and free sides do not explain the late test collapse:** they make it earlier.
      The test platens hold the specimen only by friction. Grips that can slide sideways are the
      next check.
    - Figure: `figures/checks_finite.png`. Animations (OVITO, `--cracks`):
      `figures/fracture_F5_G45_ovito.mp4` and `fracture_F5SC9_G45_ovito.mp4`, with GIFs. On the
      side faces the failure shows as a diagonal shear band through the middle layers.

    ![Finite 5×5×5 cube](examples/validation/ti64_tpms/figures/checks_finite.png)

    ![Compression of the finite 5×5×5 G45 cube](examples/validation/ti64_tpms/figures/fracture_F5_G45_ovito.gif)

12. **Random packing instead of the FCC lattice fixes most of the G45 collapse.**
    - `--packing rcp`: particles in a random close packing at the FCC number density, bonded to
      neighbours within 1.5 contact diameters. Calibrated on periodic solids to FCC's stiffness,
      Poisson ratio and flow stress; break strain 0.104 fails the tension bar at 9.9 %, as FCC at
      0.125.

      | G45, res 10 | Peak (MPa) | Below 70 % | Stress at 14.5 % |
      |---|---|---|---|
      | Test | 425 | 14.0 % | 293 |
      | FCC lattice | 436 | 9.8 % | 199 |
      | Random packing, three seeds | 428–435 | 12.7–12.9 % | 278–291 |
      | Random packing, 2×2×2 block | 432 | 12.4 % | 281 |
      | Shell packing (follows the wall), three seeds | 376–383 | 11.1–12.3 % | 245–255 |

    - **The FCC planes made the walls crack early.** With random packing the peak is unchanged,
      the collapse comes 3 % later and the post-collapse stress matches the test.
    - **Not the wall shape:** a constant-thickness wall (`--wall constant`) changes neither
      packing's collapse. **Not a smoother wall surface either:** packing the particles inside the
      wall (`--packing shell`) layers them against the faces and loses 10 % of the peak.
    - **Blind:** P30 improves on every measure (stress at 14.5 %: 87 MPa against FCC 15, test 104),
      P45 peaks at 429 MPa against FCC 457 and test 400, G30 is roughly neutral.
    - **Mixed particle sizes** (`--poly 0.3`, calibrated the same way, break strain 0.110) change
      nothing beyond the run-to-run spread: G45 peak 448 MPa, 70 % drop at 12.8–13.3 %. Equal
      spheres remain the choice. Figure: `figures/checks_packing.png` (FINDINGS.md section 5.11).

    ![Random packing](examples/validation/ti64_tpms/figures/checks_packing.png)

    | G45 gyroid sheet, random packing | P45 primitive sheet, random packing |
    |---|---|
    | ![G45 random packing](examples/validation/ti64_tpms/figures/fracture_RP_G45_ovito.gif) | ![P45 random packing](examples/validation/ti64_tpms/figures/fracture_RP_P45_ovito.gif) |

    Periodic cells shown 2×2×2 (`meso_render_ovito.py --replicate 2 2 2 --cracks --vmax 0.15`),
    rerun with frames every 0.2 % strain. The rerun follows the original run to 2 % strain and then
    departs at round-off level once bonds break: same peaks, G45 70 % drop at 14.5 % against 12.9 %,
    P45 identical to 9.5 %. G45 strain gathers in bands through the sheets and cracks spread slowly;
    P45 fails in diagonal shear bands through the necks. MP4s: `fracture_RP_G45_ovito.mp4`,
    `fracture_RP_P45_ovito.mp4`.

**What this means for predictions:**
- Elastic response: predictive for walls that are well printed.
- Yield: about 10–25 % conservative.
- Plateau: needs the real bulk hardening of the printed material.
- Peak stress: within about 10 % with the bulk hardening near 1 GPa and `--break-strain`
  calibrated to the alloy's elongation.
- Collapse strain and mode: with random packing (`--packing rcp`, item 12) the G45, G30 and P30
  cells collapse within about 1.5 % strain of the tests. With the FCC lattice they are indicative only. A finite block shows how it fails (shear band or
  layer collapse) but collapses early, the 5×5×5 test cube with clamped grips at 4–5 %. The periodic cell matches the G30 and P30 collapse
  (G30 with `--break-tension-only`); the denser G45 cell still collapses early, and neither the
  break strain, friction, the printed wall thickness, cell-to-cell density variation nor a
  stress-state dependent break strain fixes it without spoiling the other lattices.
- Thin LPBF walls need their real, load-bearing thickness (`--thickness-offset`, a µCT scan),
  not the weighed density.

### Options: periodic lattice, Poisson ratio, plasticity with hardening, physical units

| Option | What it does |
|---|---|
| `--periodic` | Infinite lattice: periodic in x, y and z. z is compressed with `fix deform`; x and y are held at zero stress (Berendsen barostat). The stress is −p_zz of the cell, with no platens and no face effects. Default rate 10⁻⁴; the barostat lags at 10⁻³. |
| `--cells 3` / `--offset 0.5 0.5 0.5` | Larger blocks, and a shift of the TPMS pattern relative to the faces. |
| `--nu 0.37` | Poisson ratio other than 0.25. Pair springs always give C₁₂ = C₄₄ (Cauchy), hence ν = 0.25. The many-body volumetric term of `bpm/spring` (`volume/factor`, a_v = c·k·r₀) changes only the shear stiffness: G = 1 + c and K = 5/3 (units k₁/a), so ν = (3 − 2c)/(2(6 + c)). The stiffnesses are rescaled so E stays 1. A periodic solid gives ν 0.369 for 0.37. |
| `--yield-stress`, `--hardening` | Bond plasticity with linear strain hardening (next paragraph). Both take GPa with `--E-s`. |
| `--out-every 0.0001` | Strain between rows of `stress_strain.txt` (default 0.001). Finer output resolves early yield and small-strain moduli. |
| `--packing rcp` / `shell`, `--poly 0.3`, `--wall constant` | Random close packing instead of the FCC lattice (calibrated to FCC; item 12 of the validation); a random packing that follows a constant-thickness sheet wall; mixed particle sizes (lognormal, relative SD); a constant-thickness sheet wall cut from any packing. |
| `--relax 20` | Relaxation before loading, 20 τ: damped dynamics at zero strain, the periodic box at zero stress on x, y and z. This is the spring model's geometry optimisation. FCC, `rcp` and `shell` start force-free anyway (rest lengths are the built distances); `--poly` starts with about 4 MPa of residual stress from unbonded small neighbours, which this removes. The model is athermal, so there is no NPT equilibration. |
| `--fatigue --fatigue-smax 68 --fatigue-r 0.1 --fatigue-cycles 60`, `--fatigue-damage cm 0.28 2.45` | Stress-controlled cycling instead of monotonic loading (next section). |
| `--E-s 65.75 --rho-s 6.23 --cell-size 1e-3` | Physical units: `analyze` prints E* in GPa and the rate in s⁻¹ (10⁻⁴ per τ is 325 s⁻¹ for 1 mm cells). |

**Plasticity with strain hardening.** Every bonded pair has two springs in parallel:
- **Plastic spring** (`bpm/spring/plastic`): perfectly plastic. Its rest length follows the
  deformation once the bond strain passes its yield strain. Yield strains are spread over
  ×(1 ± 0.5) in 5 bond types (`--yield-scatter`), so identical bonds do not all yield at once.
  These springs carry shear stiffness G − G_o.
- **Non-yielding spring** (`bpm/spring` with the volumetric term): carries the rest of the bulk
  modulus and a shear stiffness G_o.

Once the plastic springs yield, the solid keeps G_o, which is the hardening. Because most of
the bulk stiffness is in the non-yielding network, any ν ≥ 0.25 works, and plastic flow nearly
conserves volume (periodic solid at 10 % strain: ΔV = −2.5 % for ν 0.37, against −7.6 % with
ν 0.25, where the plastic springs carry the bulk modulus too).

**Calibration.** Fitted on periodic solids, linear in ν between the two fitted values:
- 0.2 % yield: σ_y = A(ν)·G_p·ε_p + 0.049·G_o, with A = 3.42 (ν 0.25) and 4.05 (ν 0.37).
- Hardening, measured over 4–11.5 % strain: H = B(ν)·(G_o − G₀(ν)).

`--yield-stress` and `--hardening` invert these relations.

**Inputs from experiment, not MD.** The yield stress and hardening come from the bulk
compression test of the alloy (`examples/experiment/`, corrected for machine compliance).
The test gives a 0.2 % yield of 670 MPa and a hardening of about 2.5 GPa from 4 to 24 %.
They do not come from the MD polycrystal: its 2.5 GPa yield reflects a nanocrystal at
10⁸ s⁻¹ and is unreliable for the alloy. The elastic constants (E_s = 65.75 GPa, ν 0.37)
are from MD.

Check with a periodic solid at ν 0.37, `--yield-stress 0.67 --hardening 2.5 --E-s 65.75`:

| | Model | Experiment |
|---|---|---|
| 0.2 % yield | 691 MPa | 670 MPa |
| Hardening (4–11.5 %) | 2.54 GPa | 2.5 GPa |
| Stress at 2 / 5 / 10 % | 798 / 961 / 1091 MPa | 777 / 881 / 1013 MPa |

The model's elastic-plastic knee is sharper than the test's, so the model runs 3–9 % high
beyond the knee.

**Hardening against the earlier perfectly plastic runs.** Set-up: periodic lattices, ρ = 0.5,
1 cell, `--res 20`, 650 s⁻¹ for 1 mm cells, all with a 0.67 GPa yield
(`examples/meso_results/meso_hardening.csv` and `.png`, made with
`examples/meso_plastic_compare.py`). The ν 0.37 runs were stopped at 5 %.

| MPa | Perfectly plastic ν 0.25: at 4 % / 8 % / peak | Hardening ν 0.25: at 4 % / 8 % | Hardening ν 0.37: at 4 % |
|---|---|---|---|
| Solid | 518 / 716 / 833 at 1.8 % (collapses) | 912 / 1034 | 924 |
| Gyroid network | 162 / 161 / 164 at 5.5 % | 182 / 210 | 190 |
| Gyroid sheet | 186 / 171 / 186 at 4.1 % | 215 / 242 | 227 |
| Primitive network | 73 / 135 / 147 at 6.3 % (collapses) | 206 / 240 | 261 |

- **Same initial yield:** gyroid network 113 → 118 MPa, gyroid sheet 156 → 151 MPa (0.2 % offset).
- **No softening with hardening:** without hardening the lattices peak at 4–6 % and then soften.
  With hardening they keep rising, and at 8 % they carry 30–80 % more stress.
- **Collapse removed:** the perfectly plastic solid and primitive network collapse in bursts
  (the perfectly plastic bond lattice has no tangent stiffness left and compacts). The
  non-yielding network removes this.
- **Effect of ν 0.37 instead of 0.25:** +4–5 % for the gyroids at 4 %, but +27 % for the
  primitive network. Its struts and nodes are loaded under multiaxial stress, so its plastic
  response depends on the solid's ν.

**LAMMPS issue, workaround and patch.** The two networks need `bond_style hybrid` of two BPM
styles. In LAMMPS 22 Jul 2025 and 30 Sep 2026, the BPM bond history (`fix BOND_HISTORY`)
scrambles the plastic springs' rest lengths at the first neighbour-list rebuild:
- A periodic solid's stress halved at the first rebuild (1.28 → 0.58 GPa at 2.4 % strain).
- The same input with no rebuild gave a smooth curve.
- Cause: on the first bond compute the history array is filled in the order of the hybrid
  substyle's own bond list, but it is read back in the order of the full bond list.

By default these runs therefore use `neigh_modify once yes` (lists built once). Bonds are
unaffected, but new contacts between unbonded particles are not detected. That is fine at
small and moderate strain; it is not suitable for densification. Plain perfectly plastic runs
(ν 0.25, no hardening, one bond style) rebuild normally.

`patches/lammps-bpm-hybrid-history.patch` fixes it, plus three related bugs that appear once bonds
break with rebuilds on:
- A broken bond misaligned the overlay's stored rest lengths, and the solid shattered at failure.
- An error, "Special bond i j not found", for pairs joined by both a plastic and an overlay bond.
- On several MPI ranks with `--nu` (the `volume/factor` term of `bpm/spring`), the run hung at the
  first broken bond: only the rank that broke it joined a communication step that needs every rank.
  With the fix, a G45 cell with bond breaking on 2 ranks matches the serial run exactly to 10 %
  strain, past which round-off grows once many bonds have broken (1 % at 15 %). A larger block
  (18,864 particles) on 4 ranks still crashed with a segmentation fault at 10.5 % strain; it was
  finished in serial from its checkpoint. Large fracture runs are safest in serial.

Apply it with `patch -p1` in the LAMMPS source, then rebuild with the BPM package. With patched
LAMMPS:
- `--rebuild` restores the usual rebuilds:
  - With 18 rebuilds or 2 MPI ranks, an 864-particle plastic solid reproduces the no-rebuild
    curve to round-off.
  - With bond breaking, it reproduces the no-rebuild tension curve exactly, through failure.
- `--checkpoint 0.01` (periodic runs and finite blocks) writes a restart file every 1 % strain and an
  `in.resume`. After an interruption, `python3 meso_tpms.py resume DIR --lmp /path/to/lmp`
  trims the outputs to the newest restart and continues. A resumed run matches an
  uninterrupted one to 0.03 %. With bond breaking it matches until bonds start to break; after
  that, round-off decides which of two near-critical bonds breaks first. A res-6 G30 cell resumed
  at 2 % departs from the uninterrupted run at 6–8 % strain, by up to 19 % of the peak after
  collapse, with or without `--friction`. Treat post-collapse curves as one sample from such a spread.
- Resuming works in serial only: on several MPI ranks, LAMMPS 30 Sep 2026 aborts in setup.
- Restart files do not keep the `bpm/spring` coefficients under `bond_style hybrid`, so
  `in.resume` sets all bond coefficients again.
- `--break-tension-only` (with `--break-strain`) uses a bond keyword the patch adds,
  `break/compression no`: only stretched bonds break. Upstream LAMMPS breaks a bond when
  |strain| > ε_c, so compressed bonds break too, and its smoothing weakens them as they approach
  −ε_c.
- `--break-triax D REF` (with `--break-strain` and `--nu` other than 0.25) uses the bond keyword
  `break/triax` the patch adds: a stress-state dependent break strain (validation item 10).
  Restart files written with and without it are not interchangeable.
- `--friction MU` (with `--rebuild`) gives broken pieces Coulomb friction where they touch. The
  default contact (`pair_style bpm/spring`) is a frictionless repulsion, so a cracked layer slides
  freely. With `--friction` the input uses `pair_style granular`: the same normal spring and
  damping, plus a tangential spring (k₁/2) capped at MU × the normal force. The particles become
  spheres that can spin (`atom_style bpm/sphere`, `fix nve/sphere`), with the same mass. Bonded
  pairs are unaffected, so the curve is identical until bonds break. Build LAMMPS with the
  GRANULAR package too (`cmake -D PKG_BPM=on -D PKG_GRANULAR=on`).

### Fatigue: cyclic loading and bond damage (`meso_fatigue.py`)

```bash
# 316L gyroid sheet, periodic cell, cycled between 68 and 6.8 MPa (R = 0.1), 60 cycles
python3 meso_tpms.py build --surface gyroid --phase sheet --density 0.30 --packing rcp --periodic \
    --cells 1 --res 10 --nu 0.30 --E-s 176 --rho-s 7.9 --yield-stress 0.480 --hardening 2.50 \
    --break-strain 0.35 --break-tension-only --rebuild --erate 3e-4 \
    --fatigue --fatigue-smax 68 --fatigue-r 0.1 --fatigue-cycles 60 --fatigue-damage cm 0.28 2.45 --out runs/F68
lmp -in runs/F68/in.fatigue                       # LAMMPS with patches/lammps-bpm-hybrid-history.patch
python3 meso_fatigue.py analyze runs/F68 --csv cycles.csv [--plot sn.png]
```

The cell is compressed at a constant engineering rate until the stress reaches `--fatigue-smax`
(MPa with `--E-s`), released until it falls to R times that, and so on; x and y stay at zero
stress. R < 0 reverses into tension (R = −1 for fully reversed coupons). The run stops after
`--fatigue-cycles` or when the strain reaches `--fatigue-max-strain` (0.14). Outputs:
`stress_strain.txt` (with a cycle column, and the largest and summed damage), `cycles.txt` (one
line per peak and valley) and `tpms.dump` (one frame per peak; `--fatigue-dump continuous|none`).
`analyze` prints per cycle the peak and valley strain, ratcheting, plastic strain range, secant
unloading modulus, dissipated work, broken bonds, largest damage and the cycle of collapse.

Without damage the plastic bonds shake down, and every load below the monotonic limit runs out.
`--fatigue-damage` gives each plastic bond a damage D (LAMMPS bond keyword `fatigue/damage`, patch
item 9). A damaged bond is softer in tension only, k(1 − D), breaks when stretched past ε_c(1 − D),
and fails at D = 1 together with its overlay bond.

| Law | How D grows | Notes |
|---|---|---|
| `cm EF M` (recommended) | At each reversal of a bond's slip direction, the slip range Δ of the half cycle just closed adds (Δ/2EF)^M | Coffin-Manson per bond, Δ/2 = EF(2N_f)^(−1/M). Monotonic loading and the first loading of a test are undamaged. EF also sets the bond's monotonic ductility (a range of 2EF is a whole life), so a small EF is not a mere speed-up |
| `pcum A B PTHR` | D = A·max(0, p_cum − PTHR)^B, p_cum = Σ\|slip\| | The first proposal, kept for comparison: it damages the first loading, its life exponent is −1 whatever B is, and ringing at collapse adds to p_cum |

Calibration (FINDINGS 6.1): run fully reversed solid coupons (`--surface solid --fatigue-r -1`)
at three or four amplitudes, then fit them against the alloy's Coffin-Manson law (ε′f, c):

```bash
python3 examples/fatigue/calibrate_cm.py --target 0.30 -0.5 runs/cpn_* --plot cal.png
```

The script fits the coupons' own strain-life law for each `cm EF M` and proposes the next EF and M.
For 316L with the settings above, start from M = 1.21/(−c) and EF = 0.93 ε′f, then correct once. `cm 0.28 2.45`
reproduces 0.30 (2N)^−0.5 to within ±10 % in life over Δε_p 1.5-5.7 %, about the scatter between
two random packings. That target is illustrative; use the alloy's published values. With this law the
gyroid sheet lattice (0.30, R = 0.1, strength 73 MPa) collapses by fatigue at cycle 438 at 71 MPa,
while the same cell without damage shakes down and runs out at 700. The first bond fails at
cycle 404, by overload from damaged neighbours while the largest D is 0.78, and the cell then
ratchets to collapse. At 70 MPa it runs out at 1,200 cycles, carrying 11 broken bonds and 37 % less
unloading stiffness. A second packing at 71 MPa collapses by ratcheting at cycle 154 (167 without
damage), and at 72 MPa every cell collapses by ratcheting (cycle 64, 77 without damage).
`examples/fatigue/run_calibration.sh` reruns the calibration (`LONG=1` adds the long lattice runs;
`examples/fatigue/plot_long_runs.py` plots them).

![Calibration](examples/fatigue/calibration_cm.png)

![Long lattice runs](examples/fatigue/long_runs.png)

The published LPBF 316L law (Pelegatti et al. 2023, doi 10.1111/ffe.13992: ε′f 0.668, c −0.597,
R = −1) is calibrated in two rounds (FINDINGS 6.1; `PUB=1 run_calibration.sh`): the recipe's
`cm 0.62 2.03` gives lives 1.33× too long, and `cm 0.552 2.0` reproduces the law (coupon fit
0.661 (2N)^−0.597 on one packing, lives within 4 %; 9-14 % shorter on a second packing).

![Calibration to the published law](examples/fatigue/calibration_pub.png)

With `cm 0.552 2.0` the same lattice collapses at cycle 447 at 71 MPa (438 with the illustrative
law) and at cycle 1,067 at 70 MPa (a runout at 1,200 before); a second packing runs out at 1,200
cycles at 70 MPa and ratchets to collapse at cycle 156 at 71 MPa. At the cell's plastic strain
range (about 0.5 %) the published law is the more damaging of the two; on the coupons (1.5-5.7 %) it
is the less damaging (FINDINGS 6.1; `PUB=1 LONG=1 run_calibration.sh`).

![Long lattice runs, published law](examples/fatigue/long_runs_pub.png)

Ratcheting and fatigue are told apart by running the same packing with damage on and off
(FINDINGS 6.2; `examples/fatigue/plot_ratchet_vs_fatigue.py`):

![Ratcheting and fatigue](examples/fatigue/ratchet_vs_fatigue.png)

![Fatigue checks](examples/fatigue/fatigue_checks.png)

Checks (FINDINGS section 6; `examples/fatigue/run_fatigue_checks.sh` reruns them, about 6 h on
4 cores). Parameters are illustrative (`cm 0.3 2`: ε′f 0.3, c −0.5, not calibrated):
- **(a) Solid coupons, R = −1:** collapse at cycle 117 (750 MPa, Δε_p 2.4 %) and 248 (680 MPa,
  1.6 %); 620 MPa runs out at 300. Life ∝ Δε_p^−1.7 for M = 2, 2.5-3 times shorter than the input
  law: EF_match ≈ 0.5.
- **(b) Gyroid sheet, 68 MPa (0.93 × the 73 MPa strength), R = 0.1:** with `cm` the first loading
  equals the undamaged run row for row and damage then grows by 0.003 per cycle (largest D 0.23
  at cycle 60, no bond broken yet). `pcum` damages cycle 1 and collapses at cycle 28.
- **(c) Accelerated `cm 0.1 2`:** collapse at cycle 9 (71 MPa) and 44 (68 MPa); 64 and 60 MPa
  run out at 80 cycles. Life depends on load. With EF 0.1 the bonds are brittle: the one-cell model
  loses every bond once the collapse starts.

Costs: 10-25 s per cycle for a 1,200-particle cell on one core. With calibrated EF, lives at
0.8-0.9 of the strength are hundreds to thousands of cycles; lower loads need cycle jumping, which
is not implemented.

## What FCC vs BCC changes

The CG map does not depend on the crystal structure, so the same rescaled potential serves
both lattices. What changes is:

* **Bead lattice:** 4 beads per cubic cell for FCC, 2 for BCC.
  `a_CG = n·a0`.
* **Lattice constant:** the random alloy is relaxed **in the chosen lattice** with the
  *atomistic* potential. That means an 864-atom FCC or 1024-atom BCC supercell, a coarse E(a)
  scan, then `box/relax`. The scan makes the result robust to a poor first guess. The first
  guess itself comes from Vegard's law on the atomic volumes in the potential header,
  converted to the target lattice. Header lattice labels are sometimes wrong: the Zhou EAM
  generator, for example, labels W "fcc".
* **Checks:** the pure-element check relaxes every element as both FCC and BCC, which confirms
  each atom type is the intended element. `--compare-phases` reports `E_BCC − E_FCC` for the
  random alloy. **Verify** warns when the random alloy is unstable in the chosen lattice.

## Verification (`--verify`)

* **Static tests, two configurations.** One is a distorted random-alloy bulk. The other is the
  same bulk with gyroid holes, which adds free surfaces (low-density EAM regions, MEAM
  screening). Coordinates are written at full precision. The AA and CG energies, all six
  stress components and every per-atom force must agree as n³, 1 and n² (typical agreement:
  10⁻¹⁴).
* **Dynamics:** 1 ps NVE at T (AA) and at n³T (CG), compared every 200 steps.
* **MEAM:** the exactness reference is the atomistic potential with ZBL switched off, as in the
  CG model. A `*_AA_noZBL.meam` file is written for this. When ZBL was on in your potential
  (explicitly or by the LAMMPS default), its effect is reported separately, against the
  original potential.
* **Instability flag:** when the random alloy is unstable in the chosen lattice (T rises during
  NVE), trajectories diverge through chaos even though the map is exact. The static tests
  still prove exactness, and you are warned that the lattice may be the wrong choice.
* **Failure stops the run:** if a static test fails, no model is written and the CLI exits with
  code 2.

## How each format is rescaled (E_CG(X) = n³·E(X/n))

| Format | Rescaling |
|---|---|
| EAM/alloy, EAM/FS | F × n³, r·φ × n⁴, ρ(r/n) (same values on an n-times longer r-grid), mass × n³ |
| ADP | as EAM, plus dipole u × n^½ and quadrupole w × n^−½ (μ and λ enter squared) |
| MEAM library | atwt, esub × n³; alat × n |
| MEAM parameters | Ec, delta × n³; re, rc, delr × n; repuls × n when `erose_form = 1` (the Rose energy then contains repuls/r); the default rc = 4 Å and delr = 0.1 Å are written out and scaled; ZBL off |

Unknown MEAM keywords are refused rather than copied unscaled, and setfl files must match
their format's table size exactly.

## Validated with real potentials

These checks used LAMMPS (22 Jul 2025), n = 5, at 300 K.

| Alloy | Lattice | Potential | a0 (random alloy) | E_BCC − E_FCC | Static check | 1 ps MD |
|---|---|---|---|---|---|---|
| CoCrFeMnNi | FCC | 2NN-MEAM, Choi *et al.* 2018 | 3.5953 Å (expt. ≈ 3.59–3.60) | +33.7 meV/atom | 1.7×10⁻¹³ | 3.1×10⁻¹² |
| NbMoTaW | BCC | ADP, Starikov (W-Mo-Nb-Zr-Ti-Ta) | 3.2288 Å (expt. ≈ 3.21) | −222 meV/atom | 1.7×10⁻¹³ | 4.2×10⁻¹² |
| TiZrNbTa | BCC | ADP, Starikov | 3.3574 Å | −45 meV/atom | 7.2×10⁻¹⁴ | 2.1×10⁻¹² |

Both potentials load without changes. For the MEAM pair, select the library and parameter file
together; the element order defaults to Co Ni Cr Fe Mn, and ZBL is already off in that file.
The pure-element checks reproduce each potential's reference lattice constants. In CG MD
(gyroid, 40 % dense, NPT at 300 K, then compression), both lattices stay at 300 K and
0 bar during equilibration and give positive compressive stress (`docs/stress_strain_user_potentials.png`).

## Output (in the output folder)

| File | What it is |
|---|---|
| `<surface>_<lattice>_<elements>_cgn<n>.data` | CG data file |
| `…_run.in` | LAMMPS input: minimise → NPT equilibration → optional compression |
| `*_CG_n<n>.*` | The rescaled potential, next to a copy of yours |
| `…_equilibrated.data`, `…_equilibrated.restart` | Written by the run, after equilibration |
| `…_config.json` | Your settings; reload them in the GUI or CLI |
| `…_summary.json` | a0, energies, check results, type → element map, bead counts |
| `checks/` | Inputs and logs of every check run |

The stress in `…_stress_strain.txt` is the whole-box value in GPa, positive in compression.
For a periodic TPMS cell this is the apparent stress of the cellular material.

## History: changes relative to the first `cg_hea_tpms.py` script

* FCC **and** BCC, a GUI, potential auto-detection and validation, a target relative density,
  dangling-bead pruning, a surface-bead (wall thickness) warning, and a choice of compression
  axis.
* **Stress sign:** the compression stress had the wrong sign. It was written as `−pzz`, which
  is negative in compression; it is now `+pzz`. On a dense block at 3 % strain the output went
  from −3.0 GPa to +3.0 GPa.
* Merged from the `cg_hea_tpms_flexible.py` variant: the stress-sign fix, `erose_form = 1` support, ADP,
  per-atom-force / full-stress / free-surface static checks at full precision, a strict MEAM
  keyword list and exact setfl table sizes, Fortran `D` exponents, `--box-nm`, `--dt-cg`,
  `--tdamp`, `--pdamp`, the restart file after equilibration, sorted dumps and a
  scale-consistent minimiser tolerance.
* **MEAM `rc`/`delr` defaults:** they were not rescaled when the parameter file relied on
  LAMMPS defaults (4.0 Å / 0.1 Å). The CG cutoff stayed 4 Å, so the CG model was wrong. They
  are now written explicitly, scaled by n.
* **ZBL:** it is switched off for every pair of the library elements. Before, it was only
  switched off up to the largest index found in the parameter file, so it stayed on when the
  file had no indexed keywords or no file was given.
* **Verify for MEAM:** it used to mix the ZBL removal into the exactness test. It is now
  separated, as described above.
* Exact-count composition rounding (largest remainder), first-match element lookup in MEAM
  libraries (as LAMMPS does), `shutil` copies instead of `cp`, paths with spaces, and
  Windows-safe commands.

## Limitations

* Random solid solutions only: no chemical short-range order, no B2/L1₂ ordering.
* Cubic FCC/BCC only (no HCP).
* Supported formats: EAM setfl (eam/alloy, eam/fs), ADP and MEAM (including 2NN). Not
  supported: funcfl `.eam`, eam/he, MS-MEAM, and machine-learned potentials. In CG-MEAM, ZBL
  is off.
* No check can detect a wrong MEAM library-element order: take it from the potential's
  documentation.
* Mesoscale model:
  * Without the LAMMPS patch (`patches/`), runs are serial: the `neigh_modify once yes`
    workaround makes MPI runs wrong, so run several specimens at once instead.
  * Without the patch, no densification: new contacts are not detected (`--rebuild` needs it).
  * `--break-strain` is calibrated in tension only (`examples/meso_fracture_calibrate.sh`: ε_c 0.125
    gives the ~10 % elongation of LPBF Ti-6Al-4V at res 6).
  * Upstream LAMMPS also breaks compressed bonds; use `--break-tension-only` (needs the patch)
    for compression runs with fracture.
  * Broken pieces touch without friction unless `--friction` is given (needs the GRANULAR package).
  * Scans and defects aren't yet validated against compression tests of printed parts.

## Tests

```bash
python3 -m unittest discover -s tests -v     # set CG_HEA_LMP=/path/to/lmp for the LAMMPS tests
```

## Citation

If you use this software, please cite it (see `CITATION.cff`, or **Cite this repository** on
GitHub). Please also cite the coarse-graining method: Chalamet, Rodney & Shibuta,
*Comput. Mater. Sci.* 228 (2023) 112306. Cite the interatomic potentials you use as their
authors request.

## License

MIT © 2026 Dr. Khaled Abdelghafar. See [LICENSE](LICENSE).
