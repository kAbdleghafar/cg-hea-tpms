# Findings so far: mesoscale TPMS model and its validation

Status as of 17 December 2026. This file collects the results of the mesoscale work in one place:
the model checks, the Ti-Zr-Nb lattice results, the scaling tests, and the validation against
compression tests of printed Ti-6Al-4V lattices. The README holds the same numbers with the
commands that produce them; figures and data are in `examples/meso_results/` and
`examples/validation/ti64_tpms/figures/`.

## Summary

- **Stiffness is predictive.** Periodic cells agree with atomistic MD within about 5 % on average,
  and with the dense printed Ti-6Al-4V lattices (G30: 18.5 vs 18.1 GPa).
- **Yield is 10–25 % conservative** against the printed lattices.
- **One lattice run serves every alloy.** A lattice's curve is its solid's curve times a
  geometry-dependent knockdown K(ε/ε_y), within about 5 %. The Poisson ratio stays an input.
- **Hardening relative to yield decides whether a cell collapses.** Primitive cells with
  H/σ_y ≈ 4 collapse; with ≈ 10 they keep hardening. Ti-Zr-Nb (H/σ_y 3.7) is on the collapsing side.
- **Peak stress is within about 10 % of the tests** with 1 GPa bulk hardening and a break strain
  calibrated to the alloy's 10 % elongation.
- **Collapse strain is indicative only.** With only stretched bonds breaking, the G30 cell
  collapses at the test's strain. The thick-walled G45 still collapses 5–6 % strain early, and
  a 2×2×2 block collapses the same way, so the single periodic cell is not the cause. No single
  break strain fits both gyroids (G30 wants ≈ 0.13, G45 ≈ 0.19), and neither friction between
  broken pieces, the measured (thinner) printed wall, nor cell-to-cell density variation fixes it;
  density variation makes the collapse earlier. A stress-state dependent break strain (new bond
  keyword) fitted on G45 matches it almost exactly but makes G30, P30 and P45 collapse too late:
  the bond model sees the same local state where both gyroids crack. A finite 5×5×5 cube, the
  test specimen's size, collapses even earlier (below 70 % at 4.9 %): its clamped grips
  concentrate the strain in the middle layers.
- **The FCC lattice itself was the main cause of the early G45 collapse.** Packing the particles
  at random (`--packing rcp`, calibrated to the same stiffness, Poisson ratio, flow stress and
  tension-bar failure strain as FCC) moves the G45 70 % drop from 9.8 % to 12.4–12.9 % strain
  (test 14.0 %) and the stress at 14.5 % from 199 to 278–291 MPa (test 293), with the peak
  unchanged. Three seeds and a 2×2×2 block agree. Blind, it also improves P30 and P45 and is neutral
  on G30 (section 5.11).
- **Fatigue module (section 6).** Stress-controlled cycling (`meso_tpms.py --fatigue`,
  `meso_fatigue.py`) and a bond fatigue damage of Coffin-Manson form counted per slip reversal
  (`--fatigue-damage cm EF M`). It leaves monotonic loading and the first loading undamaged, softens
  bonds in tension only and removes fully damaged bonds with their overlay. Calibrated on solid
  coupons (section 6.1): with M = 1.21/(−c) and EF = 0.93 ε′f the coupons follow the bulk
  Coffin-Manson law to within ±10 % in life. The target law used is illustrative (ε′f 0.30,
  c −0.5). The published LPBF 316L fit (Pelegatti et al. 2023: ε′f 0.668, c −0.597) is calibrated
  too, in two rounds, with `cm 0.552 2.0` (lives 0.96-0.99 of the law on one packing, 0.86-0.89 on a
  second). In the gyroid sheet lattice (0.30)
  the illustrative law gives a simulated life of 438 cycles at 71 MPa (0.97 of the strength; the
  control without damage settles and runs out at 700) and a runout at 1,200 cycles with 11 broken
  bonds at 70 MPa. The published law gives 447 cycles at 71 MPa and 1,067 at 70 MPa (a runout at
  1,200 on a second packing).
- **Seven LAMMPS bugs were found and patched**, and four bond keywords added
  (`patches/lammps-bpm-hybrid-history.patch`); one
  multi-rank crash in large fracture runs remains open.

## 1. The model and its convergence

`meso_tpms.py` fills the TPMS solid with particles on an FCC lattice, joined by damped springs to
first and second neighbours (exactly isotropic, ν 0.25; `--nu` adds a volume term for other
Poisson ratios). Plastic bonds with linear hardening and bond breaking are optional.

| Check | Result |
|---|---|
| Solid block | E = 1.02–1.025 E_s, ν 0.250–0.253 at resolutions 12–20 (the extra 2 % is the clamped faces) |
| Periodic solid at ν 0.37 | ν 0.369 |
| Strain rate, elastic | 10⁻³ to 10⁻⁴ changes E*/E_s by ≤ 0.6 %: 10⁻³ is quasi-static for the modulus |
| Strain rate, plastic | 5× and 10× faster than 10⁻⁴ raise the post-yield stress by 4 % and 8–9 %; use 10⁻⁴ |
| Resolution, network | Converged within about 1 % from res 12 to 20 |
| Resolution, thin walls | Sheet about 2 % low at res 20; gyroid network ρ 0.3: K 2–6 % lower at res 20 than at 14, so use res 20 |
| Resolution, solids | Res 10 and 14 agree within 0.1 % |
| Resolution, animation run | The res 10 run in the tutorial underestimates stiffness by about 22 % |

## 2. Ti-Zr-Nb lattices: elastic moduli

All 7 surfaces, network and sheet, at ρ 0.4 / 0.5 / 0.6 (42 specimens, 2×2×2 blocks, res 20):
E*/E_s ranges from 0.07 (Neovius network, ρ 0.4) to 0.39 (primitive network, ρ 0.6). Gibson–Ashby
exponents m: 1.5–2.5 for most, 4.1 for the Neovius network, whose thin necks at the platens make it
face-sensitive. Full table: README, `examples/meso_results/meso_moduli.csv`.

**Against MD (40 nm cells):**
- Clamped 2×2×2 blocks: within ±11 % for all 15 shared cases.
- Periodic cells: mean |difference| 5.3 % at ν 0.25 and 5.0 % at ν 0.37. Gyroid network +1.5 to
  +2 %, gyroid sheet −0.5 to +3.7 %, diamond +3 to +5 %, IWP +11 %, primitive network −8 to −4 %.
- The remaining gaps come from geometry and MD-only effects (grains, strut surfaces), not from ν.

**Other elastic effects:**
- ν 0.25 → 0.37 changes E*/E_s by −1.6 to +4.2 %.
- A clamped 2×2×2 block is 2–4 % stiffer than the periodic lattice for gyroid and diamond
  networks, 5–8 % softer for the gyroid sheet and IWP, equal for the primitive network.
- 2×2×2 → 3×3×3 cells changes little (−1.2 % gyroid, 0 % primitive); the Neovius network moves by
  12 % with block size and face position. Prefer periodic cells for lattice moduli.

## 3. Scaling: one lattice result for every alloy

25 periodic cells, five materials, five geometries (`examples/meso_proof.sh`).

| Spread (max − min)/mean | E*/E_s | K at ε_y | K at 2ε_y | K at 4ε_y |
|---|---|---|---|---|
| Yield varied 2.5× | 0 % | 0.4–4.2 % | 0.2–5.2 % | 1.9–3.7 % |
| ν 0.30–0.42 | 4.3–8.2 % | 3.2–7.7 % | 1.6–10.4 % | 1.5–10.6 % |

- Yield scales out: the input is the alloy's own bulk stress–strain curve. Compare lattices at the
  same ε/ε_y, not by the 0.2 % offset yield, which drifts by up to 11 %.
- Res 20 and strains to 15 % confirm it, except where a cell collapses.

**Hardening test** (primitive network ρ 0.5, hardening swapped between two alloys):

| σ_y/E_s | H/σ_y | Collapse | Peak strain | Stress at 15 % / peak |
|---|---|---|---|---|
| 0.004 | 9.9 | no | – | 1.00 |
| 0.010 | 9.6 | no | – | 1.00 |
| 0.004 | 4.3 | yes | 12.6 % | 0.93 |
| 0.010 | 3.7 | yes | 9.6 % | 0.50 |

H/σ_y decides whether the cell collapses; the yield decides when. Before the collapse K barely
depends on hardening (within 4–6 %).

## 4. Scans and printing defects

`--voxels` builds a specimen from a µCT image; `--thickness-offset`, `--roughness`, `--porosity` and
`--powder` add defects. A designed gyroid written as a noisy 20 µm image and read back matches at
99.8 %; pores and powder hit their targets within 0.1–0.2 %. These tools are not yet validated
against tests of printed parts.

## 5. Validation: LPBF Ti-6Al-4V sheet TPMS in compression

**Data:** sheet gyroid (G) and sheet primitive (P), 10 mm cubes at design densities 15, 30 and
45 % (doi:10.17632/hmvg6rhfxj.2, CC BY 4.0). **Model:** periodic single cells at the printed
densities, E 110 GPa, yield 1.0 GPa, ν 0.34. The test strain is corrected for a machine compliance
of 0.104 /GPa, fitted from the four specimens with printed density ≥ 0.35.

### 5.1 Up to the peak

| | Result |
|---|---|
| Initial slope | G30 18.5 GPa (model) vs 18.1 (test); thin walls softer than the model: G15 3.6 vs 8.2, P15 3.0 vs 3.8 GPa |
| 0.2 % yield, model/test | G30 0.90, G45 0.87, P30 0.78, P45 0.85, P15 0.75 |
| G15 | About 2× too strong: its printed density includes attached powder (roughness Sa 283 µm on a 151 µm wall) |
| After yield | With 3 GPa hardening the model keeps rising; the tests level off, then collapse |

### 5.2 Why the tests collapse and the cells did not

1. **Bulk hardening sets the trend, not the collapse.** With 0–0.5 GPa hardening the model levels
   off like the tests, 5–14 % above them at 4–6 % strain. The knockdown carries a run to another
   hardening within 3 %.
2. **A 2×2×2 periodic block changes nothing without fracture:** within 1 % of the single cell to
   15 % strain for G30 and P30.
3. **Wall fracture gives the peak.** Break strain ε_c 0.125, calibrated on a tension bar to the
   ~10 % elongation of LPBF Ti-6Al-4V. Every lattice now peaks; with 3 GPa hardening the peaks
   are 9–30 % above the tests.

### 5.3 Fracture with 1 GPa hardening

The tension bar still fails at 10.1 % strain with 1 GPa, so the calibration carries over.

| Case | Peak, model / test (MPa) | Strain at peak, model / test | Collapse (< 90 % of peak), model / test |
|---|---|---|---|
| G30 | 265 / 243 | 4.1 / 5.3 % | 6.3 / 8.9 % |
| G45 | 431 / 425 | 3.5 / 7.3 % | 5.4 / 12.4 % |
| P15 | 72 / 72 | 6.0 / 4.2 % | 9.5 / 5.9 % |
| P30 | 238 / 221 | 6.1 / 5.3 % | 8.5 / 9.1 % |
| P45 | 452 / 400 | 7.8 / 5.6 % | 11.4 % / not reached |

Peaks are within about 10 %; the gyroids peak and collapse early, the primitives peak late.

### 5.4 Finite 3×3×3 blocks with free sides

Bonded grips, no periodic boundaries, res 10, against periodic cells at the same settings.

| | Peak (MPa) | At peak | Below 90 % | Below 70 % |
|---|---|---|---|---|
| G30 test | 243 | 5.3 % | 8.9 % | 10.6 % |
| G30 finite block | 229 | 3.2 % | 4.3 % | 6.5 % |
| G30 periodic cell | 249 | 5.0 % | 6.4 % | 9.1 % |
| P30 test | 221 | 5.3 % | 9.1 % | 10.5 % |
| P30 finite block | 204 | 4.7 % | 7.4 % | 8.7 % |
| P30 periodic cell | 217 | 6.4 % | 8.9 % | 13.0 % |

- The blocks fail the way printed lattices do: the gyroid along a diagonal shear band, the
  primitive in a flat band through the middle row that collapses layer by layer
  (`figures/fracture_FB_G30_ovito.mp4`, `fracture_FB_P30_ovito.mp4`, rendered with OVITO).
- The free sides lower the peak by 6–8 % and bring the collapse forward. The test cubes, about 5
  gyroid or 3.5–4 primitive cells across, sit between block and cell.

### 5.5 Bonds broke in compression too: tension-only breaking

Upstream LAMMPS breaks a bond when |strain| > ε_c, so bonds on the compressed side of every plastic
hinge broke. The patch adds `break/compression no` (`--break-tension-only`). The tension
calibration is unchanged (half peak at 9.9 % vs 10.1 %).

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

- **G30:** the periodic cell now peaks and collapses at the test's strains. Compression breaking
  caused its early collapse.
- **G30 finite block:** still collapses early; the free sides, not compression breaking, cause it.
- **G45:** the peak moves later (3.5 → 4.9 %) but the cell still collapses about 6 % strain before
  the test, with only 1.6 % of bonds broken by 7 %.
- **G45 2×2×2 periodic block:** follows its single cell (peak and collapse strains within 0.1 %
  strain, stresses within 2 % of the peak on average). So the early collapse is not a
  single-cell artifact; the cause is in how the model treats the thick walls.

### 5.6 Break strain sensitivity, and the primitives with tension-only breaking

G30 and G45 cells at res 10, tension only, hardening 1 GPa, at ε_c 0.125, 0.15 and 0.20; P30 and
P45 at res 14 both ways and tension only.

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

Tension bar (res 6, tension only, 1 GPa), strain where it falls to half its peak:

| ε_c | 0.125 | 0.15 | 0.20 |
|---|---|---|---|
| Elongation | 9.9 % | 12.1 % | 16.4 % |

- **The break strain moves the collapse, not the peak.** From 0.125 to 0.20 the peak rises
  3–4 %; the collapse moves 4–6 % strain later.
- **No single value fits both gyroids.** Interpolated on the 90 % drop, G30 fits ε_c ≈ 0.13 and
  G45 ≈ 0.19. At 0.19 G30 would collapse near 13 % against 8.9 % in the test, and the bulk
  elongation would be 15–16 %, more than LPBF Ti-6Al-4V usually reaches.
- **The sign is wrong for a bending size effect.** The thick G45 wall would need to stretch
  further before cracking than the thin G30 wall; a real size effect in bending would favour the
  thinner wall. So the break strain is not the cause. The next suspect is the printed G45
  geometry (wall shape, defects).
- **Primitives: tension-only breaking is no better overall.** P30 now collapses late (90 % drop
  at 10.7 % vs 9.1 %; it was 8.5 % both ways), and after collapse carries about 15 MPa against the
  test's 105 MPa. Broken pieces meet through frictionless contact (`pair_style bpm/spring`), so a
  cracked layer slides freely. P45 collapses at 9.4 % (11.4 % both ways); the test stops at 6.7 %,
  so neither can be checked.

### 5.7 Printed wall thickness and friction

G30 and G45 cells at res 10, tension only, ε_c 0.125: walls at the measured printed thickness
(densities 0.328 and 0.475 instead of the weighed 0.426 and 0.589) and Coulomb friction 0.5
between broken pieces (`--friction`, new); P30 at res 14 with friction.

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

- **Walls at the measured printed thickness are far too weak.** G30 peaks at 150 MPa and G45 at 277
  against 243 and 425: the material that makes the weighed density exceed the measured wall carries
  load. The thinner G45 wall drops below 90 % later (9.0 % vs 7.4 %) but below 70 % at about the
  same strain (10.1 %), still 4 % strain before the test.
- **Friction changes nothing that matters.** The curves are identical until bonds break and then
  differ by a few MPa. At 15 % strain, contacts between unbonded particles carry only 3.5–8 % of the
  axial stress, with or without friction: the cracks open rather than press shut, so friction has
  little to act on. The P30 post-collapse level stays at about 15 MPa against the test's 103.
- **So the G45 early collapse survives every check so far:** a larger periodic block, a higher break
  strain (short of an unrealistic one), tension-only breaking, friction, and thinner walls. What
  remains untested: cell-to-cell variation in a finite cube (in a real 5-cell cube the cells do not
  all fail at once, which spreads the collapse), and a failure strain that depends on the stress
  state (triaxiality) instead of one bond strain.

### 5.8 Cell-to-cell density variation

2×2×2 periodic blocks, res 10, tension only, ε_c 0.125, `--density-scatter` (smooth random
field, correlation length 0.5 cell; per-cell density spread ±6–8 % at 0.09–0.10, about ±13 % at
0.18; mean density unchanged):

| Case | Peak (MPa) | At peak | Below 90 % | Below 70 % | Bonds left at 15 % |
|---|---|---|---|---|---|
| G30 test | 243 | 5.3 % | 8.9 % | 10.6 % | |
| G30 single cell, uniform | 254 | 6.0 % | 8.4 % | 10.4 % | 92.4 % |
| G30 2×2×2, scatter 0.10 | 241 | 5.3 % | 7.4 % | 8.8 % | 93.6 % |
| G45 test | 425 | 7.3 % | 12.4 % | 14.0 % | |
| G45 2×2×2, uniform | 437 | 5.3 % | 7.5 % | 9.7 % | 90.6 % |
| G45 2×2×2, scatter 0.09 | 427 | 4.7 % | 6.6 % | 8.0 % | 94.0 % |
| G45 2×2×2, scatter 0.09, seed 2 | 431 | 4.9 % | 6.8 % | 8.4 % | 93.7 % |
| G45 2×2×2, scatter 0.18 | 420 | 4.1 % | 5.9 % | 7.5 % | 93.6 % |

- **Scatter brings the collapse forward.** The G45 70 % drop moves 1.3–1.7 % strain earlier at
  scatter 0.09 (two seeds agree) and 2.2 % earlier at 0.18; the peak falls only 1–4 %. G30 moves
  the same way, away from its test.
- **Damage is more localised.** Fewer bonds break (94 % left against 90.6 %), yet the block
  collapses sooner: failure concentrates where the walls are weakest.
- **So the answer to "does cell-to-cell variation spread the collapse?" is no**, at least in a
  periodic block: the weakest region sets the collapse. The finite 5×5×5 cube (section 5.10)
  behaves the same way: scatter brings its collapse forward from 4.9 % to 4.2 %.

### 5.9 Stress-state dependent break strain

Real metals stretch further before cracking in shear or compression than in tension (Johnson–Cook
type failure loci), and G45 wants a higher break strain than G30. The patch adds the bond keyword
`break/triax D REF` (`meso_tpms.py --break-triax D REF`): a stretched bond breaks at
ε_c·exp(−D(η − REF)), kept within 0.5–2.5× ε_c, with η = d / max(e, ε_c/2), e the bond strain and
d the local dilatation from the per-atom bond volumes of the Poisson-ratio term. η is 1 under
hydrostatic tension, about 0.06 in the tension bar at failure and 0 in shear.

- **Calibration kept.** REF = 0.058, the median η of the first broken bonds in the tension bar. With
  D = 12 the bar still fails at 9.6 % (9.9 % at D = 0).
- **No side effects at D = 0.** The tension bar and the G30 and G45 cells reproduce the runs without
  the keyword: identical failure strain, stress within 0.07 % of the peak before failure.
- **Fitted on G45, blind on the rest** (res 10 gyroids, res 14 primitives, tension only, ε_c 0.125):

| | Peak (MPa) | At peak | Below 90 % | Below 70 % | Stress at 14.5 % |
|---|---|---|---|---|---|
| G45 test | 425 | 7.3 % | 12.4 % | 14.0 % | 296 |
| G45, D = 0 | 436 | 5.2 % | 7.5 % | 9.8 % | 191 |
| G45, D = 6 | 445 | 6.5 % | 9.4 % | 11.6 % | 183 |
| G45, D = 12 (fitted) | 445 | 7.1 % | 11.9 % | 14.3 % | 293 |
| G30 test | 243 | 5.3 % | 8.9 % | 10.6 % | 160 |
| G30, D = 12 (blind) | 254 | 5.8 % | 10.4 % | > 15 % | 207 |
| P30 test | 221 | 5.3 % | 9.1 % | 10.5 % | 103 |
| P30, D = 12 (blind) | 239 | 8.5 % | 12.5 % | > 15 % | 200 |
| P45 test (ends at 6.7 %) | 400 | 5.6 % | | | |
| P45, D = 12 (blind) | 462 | 9.3 % | 13.6 % | > 15 % | 399 |

- **G45 is matched almost exactly**, and every blind case gets worse: G30, P30 and P45 collapse too
  late, P45 peaks at 9.3 % against 5.6 %. Peaks move by under 2 %.
- **Why.** Measured with the bond volumes the rule uses, the first cracks in G30 and G45 both form at
  η ≈ 0 (G45: −0.03 to 0 at 4–8 % strain; G30: −0.01 to +0.01 at 5–9 %), against 0.058 in the
  tension bar. The rule cannot tell the gyroids apart, so delaying G45 delays the others. An
  earlier OVITO estimate from first neighbours only had suggested G30 cracks in a more tensile state.
- **So the G45 late collapse is not a stress-state effect this bond model can resolve.** A
  per-particle stress triaxiality from the bond forces would be a finer measure; D itself should
  come from coupons in shear or notched tension, not from a lattice.
- Figure: `figures/checks_triax.png`; curves in `figures/triax_curves/`.

### 5.10 The finite 5×5×5 cube

The test specimen is a 10 mm cube, five G45 cells across. It was modelled as a finite 5×5×5 cube
(res 10, 294,909 particles, tension-only breaking, free sides, bonded grips), uniform and with
cell-to-cell density scatter 0.09. Each run took about a day in serial.

| | Peak (MPa) | At peak | Below 90 % | Below 70 % | Stress at 14.5 % | Bonds left |
|---|---|---|---|---|---|---|
| G45 test | 425 | 7.3 % | 12.4 % | 14.0 % | 293 | |
| G45 periodic cell, uniform | 436 | 5.2 % | 7.4 % | 9.8 % | 199 | 90.4 % |
| G45 periodic 2×2×2, uniform | 437 | 5.3 % | 7.5 % | 9.7 % | 197 | 90.6 % |
| G45 periodic 2×2×2, scatter 0.09 | 427 | 4.7 % | 6.6 % | 8.0 % | 154 | 94.0 % |
| G45 finite 5×5×5, uniform | 425 | 3.8 % | 4.6 % | 4.9 % | 236 | 94.2 % |
| G45 finite 5×5×5, scatter 0.09 | 400 | 3.2 % | 3.9 % | 4.2 % | 232 | 93.6 % |

- **The finite cube collapses earlier, not later.** The peak matches the test (425 MPa uniform),
  but the stress falls below 70 % at 4.9 % strain, against 9.7 % in a periodic block and 14.0 % in
  the test. Scatter brings it to 4.2 %, as in the periodic blocks (section 5.8).
- **Why: the clamped grips.** The grips are fixed in all three directions, so the end layers
  cannot spread sideways. Axial strain gathers in the middle. At 4 % mean strain the middle
  half-cell layers carry 5.4 % against 2.9 % next to the grips. The core of the middle layers
  reaches the single cell's collapse strain while the specimen as a whole is at 4 %.
- **Damage starts inside, not at the free sides.** At 4.5 % strain, 2.7–2.9 % of the bonds in the
  inner cells of the middle layers are broken, against 0.1–0.2 % in the outer ring of cells.
  The scatter run fails the same way, one cell layer off-centre.
- **After the collapse the cube carries more than the periodic cells** (232–236 MPa at 14.5 %,
  against 154–199 MPa; test 293 MPa). The broken middle band densifies while the rest is still
  intact.
- **What this leaves.** Block size and free sides are now ruled out: they make the G45 collapse
  earlier. Clamped grips are an extreme boundary condition. The test platens hold the specimen
  only by friction, and the specimens may slide outward at the ends. Grips free to slide
  sideways would test this. Figure: `figures/checks_finite.png`; animations
  `figures/fracture_F5_G45_ovito.mp4` and `fracture_F5SC9_G45_ovito.mp4` (diagonal shear band
  through the middle layers on the side faces).

### 5.11 Random packing instead of the FCC lattice

Every run so far put the particles on an FCC lattice. Its close-packed planes are flat and run
straight through a wall, so a crack can follow a plane of bonds. Real printed metal has no such
planes at this scale. `--packing rcp` places the particles in a random close packing instead
(Jodrey–Tory, packing fraction 0.63) at the same number density, bonded to every neighbour within
1.5 contact diameters (about 15 per particle) in four bond types by rest length.

- **Calibrated against FCC** on periodic solids: stiffness from the affine estimate
  μ = k Σr0² / 15V times 1.072 (non-affine softening), Poisson ratio factor 0.90, bond yield
  strains × 1.08. Result: E 0.995 against 0.992 and ν 0.340 against 0.339; flow stress within 1–3 %
  of FCC from 3 to 8 %. A break strain of 0.104 makes the tension bar fail at 9.9 %, as FCC does
  at 0.125 (the random bar's tensile peak is about 20 % lower).
- **G45 at res 10** (tension-only breaking, hardening 1 GPa):

| | Peak (MPa) | At peak | Below 90 % | Below 70 % | Stress at 14.5 % | Bonds left |
|---|---|---|---|---|---|---|
| Test | 425 | 7.3 % | 12.4 % | 14.0 % | 293 | |
| FCC lattice | 436 | 5.2 % | 7.4 % | 9.8 % | 199 | 90.4 % |
| FCC, constant-thickness wall | 397 | 5.0 % | 6.9 % | 9.7 % | 201 | 91.3 % |
| Random packing, three seeds | 428–435 | 5.0–5.4 % | 8.4–8.9 % | 12.7–12.9 % | 278–291 | 93.4–93.9 % |
| Random packing, 2×2×2 block | 432 | 5.3 % | 8.5 % | 12.4 % | 281 | 93.6 % |
| Random packing, constant-thickness wall | 422 | 6.0 % | 8.7 % | 12.9 % | 273 | 93.9 % |
| Shell packing, three seeds | 376–383 | 5.0–5.5 % | 8.9–9.1 % | 11.1–12.3 % | 245–255 | 93.9–94.1 % |

- **Random packing moves the collapse 3 % later**, close to the test, and keeps the
  post-collapse stress at the test's level. Fewer bonds break (6 % against 10 %). The peak and
  its strain do not change, so the early peak (5 % against 7.3 %) is not a packing effect.
- **Wall shape is not the cause.** A wall of constant thickness about the midsurface
  (`--wall constant`, 0.202 cell for G45) instead of the level-set wall (thickness 0.165–0.202
  along the surface) changes neither collapse strain.
- **A packing that follows the wall is worse** (`--packing shell`: particles packed inside the
  constant-thickness wall, centres kept half a diameter inside its faces). Packing against a hard
  wall layers the particles: 47 % sit in the two face layers, with a gap behind them. The
  layers are loosely tied to the core, which costs 10 % of the peak and makes the collapse earlier
  than plain random packing.
- **Blind on the other lattices** (one seed each; G30 res 10, primitives res 14):

| | Peak (MPa) | Below 70 % | Stress at 14.5 % |
|---|---|---|---|
| G30 test / FCC / random | 243 / 254 / 230 | 10.6 / 10.4 / 11.5 % | 161 / 121 / 131 |
| P30 test / FCC / random | 221 / 241 / 227 | 10.5 / 11.8 / 11.1 % | 104 / 15 / 87 |
| P45 test / FCC / random | 400 / 457 / 429 | (test ends at 6.7 %) / 11.2 / 9.5 % | – / 92 / 119 |

  P30 improves on every measure (the FCC cell lost nearly all its load at 12 %, the random cell
  keeps 87 MPa against the test's 104) and P45 peaks 7 % above the test against 14 % for FCC.
  G30 is roughly neutral: the peak is 5 % below the test and the collapse 1 % later.
- **Mixed particle sizes add nothing measurable** (`--poly 0.3`: lognormal diameters, relative SD
  0.3, packing fraction 0.646). Calibrated like the equal spheres: stiffness × 1.033 and ν factor
  0.856 give E 0.997 and ν 0.341 (FCC 0.997 / 0.340); break strain 0.110 fails the tension bar at
  9.9 % (0.104: 8.9 %, 0.115: 10.7 %). The flow stress hardens more than FCC's (+3 % at 5 %, +6 %
  at 8 %; not refitted). Runs start with `--relax 20` (residual stress 3.75 → 0.01 MPa).

| G45, res 10 | Peak (MPa) | Below 70 % | Stress at 14.5 % |
|---|---|---|---|
| Equal spheres, three seeds | 428–435 | 12.7–12.9 % | 278–291 |
| Mixed sizes, two seeds | 448 | 12.8–13.3 % | 296–300 |
| Shell packing, equal spheres | 376–383 | 11.1–12.3 % | 245–255 |
| Shell packing, mixed sizes | 392 | 14.1 % | 262 |

  The collapse moves within the run-to-run spread (a rerun of one equal-sphere seed that differs
  only at round-off level drops below 70 % at 14.5 % against 12.9 %), and the 3 % higher peak
  follows the extra hardening. Mixed sizes thin the face layers of the shell packing (from about
  560 to 400 particles per layer against 200 inside) but its peak stays 8 % below the test. Equal
  spheres (`--packing rcp`) remain the choice. A wide range of rest lengths in one bond type gave
  the shortest bonds negative stiffness in the plastic model; patch item 7 (`volume/r0`) fixes this.
- Figure: `figures/checks_packing.png` (check (r) of `checks.py`).

### 5.12 What this means for predictions

| Quantity | Status |
|---|---|
| Elastic response | Predictive for well-printed walls |
| Yield | About 10–25 % conservative |
| Plateau | Needs the real bulk hardening of the printed material |
| Peak stress | Within about 10 % with hardening near 1 GPa and a calibrated `--break-strain` |
| Collapse strain and mode | With random packing (`--packing rcp`): within about 1.5 % strain for G45, G30 and P30 cells, and the post-collapse stress near the tests'. With the FCC lattice G45 collapsed 4 % early. Finite blocks with clamped grips (the 5×5×5 test cube, FCC) collapse early |
| Thin LPBF walls | Need their real load-bearing thickness (`--thickness-offset`, µCT), not the weighed density |

## 6. Fatigue: cyclic loading and bond damage

`meso_tpms.py build ... --periodic --fatigue --fatigue-smax S --fatigue-r R` writes `in.fatigue`:
the cell is compressed at a constant engineering rate until the stress reaches S, released until it
falls to R·S, and so on (`fix halt` flips the direction; x and y at zero stress). R < 0 reverses into
tension. `meso_fatigue.py analyze` gives per cycle the peak and valley strain, ratcheting, plastic
strain range, secant unloading modulus, dissipated work, broken bonds, largest damage and the cycle
of collapse (strain 14 %). Without damage the plastic bonds shake down: the earlier 15-cycle study
of 316L and AlSi10Mg lattices gave run-outs at every load below the monotonic limit, so its S-N
curve was flat.

**Bond damage (patch item 9, `--fatigue-damage`).** Each plastic bond carries a damage D. A
damaged bond is k(1 − D) in tension and unchanged in compression (cracks close), breaks when
stretched past ε_c(1 − D), and fails at D = 1 whatever its sign, together with the pair's
non-yielding overlay bond. Two laws:

| Law | D grows | Monotonic loading | Life exponent |
|---|---|---|---|
| `cm EF M` (recommended) | per reversal of the slip direction: the slip range Δ of the half cycle just closed adds (Δ/2EF)^M | undamaged | Coffin-Manson c = −1/M |
| `pcum A B PTHR` (first proposal) | D = A·max(0, p_cum − PTHR)^B, p_cum = Σ\|slip\| | damaged once p_cum > PTHR | −1 for any B (p_cum grows linearly per cycle) |

`cm` fixes the three problems found with `pcum` in the earlier runs: damage in the first loading,
compressed bonds kept at D = 1 with zero stiffness, and a fixed life exponent.

**Checks** (`examples/fatigue/`, 316L: E 176 GPa, yield 480 MPa, hardening 2.5 GPa, break strain
0.35, RCP; damage `cm 0.3 2`, i.e. bulk-like ε′f 0.3 and c −0.5, illustrative):
- One bond cycled at ±3 % with a 1 % yield strain gets exactly the damage the law gives at each
  reversal and fails at the predicted one, with its overlay bond. A monotonic stretch to 20 % leaves
  D = 0. A restart mid-cycle reproduces the uninterrupted run exactly. Runs without the keyword
  are bit-identical to the build before it.
- **Solid coupons, R = −1** (500 particles): the largest bond damage grows linearly with cycles and
  the coupons collapse at cycle 117 (750 MPa, plastic strain range 2.4 %) and 248 (680 MPa, 1.6 %);
  620 MPa (0.9 %) runs out at 300. Life scales as Δε_p^−1.7, a little flatter than the input −2:
  the most strained bonds' slip grows less than proportionally with the coupon's range. The input
  law itself gives 300 and 733 cycles at those ranges: the coupons fail 2.5-3 times sooner, because
  bonds with low yield strain (±50 % scatter) and crowded random neighbourhoods slip more than the
  average. Section 6.1 calibrates EF and M together; matching EF alone at the input M (the
  EF_match column of `meso_fatigue.py analyze`, ≈ 0.5 here) does not give the bulk law, since the
  slope is wrong too.
- **Gyroid sheet 0.30, 68 MPa (0.93 × 73 MPa), R = 0.1** (1,201 particles): without damage the
  peak strain ratchets from 4.68 % to 5.39 % in 60 cycles (the earlier study: 4.67 % → 5.32 % in 15),
  no bond breaks. With `cm 0.3 2` the first loading is identical to the control, row for row; D grows
  by 0.003 per cycle after shakedown (largest D 0.23 at cycle 60), with slightly more ratcheting
  (5.42 %) and softening (E_unl 9.22 → 8.47 GPa vs 8.60). With EF 0.5 the first bond would fail near
  cycle 900 (extrapolated from the damage rate, not simulated). With `pcum 1 1 0.0055` cycle 1 is
  already damaged and the cell collapses at cycle 28.
- **Accelerated damage (`cm 0.1 2`) at four loads:** collapse at cycle 9 (71 MPa) and 44 (68 MPa);
  64 and 60 MPa run out at 80 cycles with largest D 0.68 and 0.44. Life depends on load, unlike the
  undamaged model.

**What the checks taught.**
1. EF also sets the bond's monotonic ductility: one reversal of range 2·EF is a whole life, as in
   Coffin-Manson at N = ½. A small EF therefore does not just speed up the test. With EF 0.1 the
   one-cell lattice had ratcheted most bonds to 0.1-0.2 slip by collapse; at the next unloading many
   failed at once, the cell rang, the vibration reversed the rest, and every bond failed within
   20,000 steps. The `pcum` run pulverised the same way, because every slip of the ringing adds to
   p_cum. EF must stay well above half the slip bonds reach at collapse, which the calibrated
   EF (0.28 for ε′f 0.3) does.
2. In a single periodic cell the collapse band is the whole cell, so the post-collapse part of a
   damaged run means little; the cycle of collapse is what to read.
3. Lives at 0.95-0.97 of the lattice strength are hundreds to over a thousand cycles with calibrated
   parameters (section 6.1), at about 20-25 s per cycle for 1,200 particles. S-N curves at lower loads need
   cycle jumping (extrapolating D over blocks of cycles), not yet available.

### 6.1 Calibration of `cm EF M` to a Coffin-Manson law

The coupon's own strain-life law is not the bond law: with `cm 0.3 2` (bond ε′f 0.3, c −0.5) the
coupons follow Δε_p/2 = 0.314 (2N)^−0.595. Bonds slip unevenly, and the coupon collapses before
every bond reaches D = 1. `examples/fatigue/calibrate_cm.py` fits the coupon law of each (EF, M)
and proposes the next pair. It uses two scalings that held in every round:
c_coupon = −k/M with k = 1.19-1.23, and ε′f,coupon = g·EF with g = 1.05-1.11.

Target: ε′f 0.30, c −0.5. This is an illustrative wrought-like law, not a published LPBF 316L fit.
The published LPBF 316L fit is calibrated below with the same coupons. Coupons: solid LPBF 316L, 500 particles, R = −1, 680-900 MPa amplitude
(Δε_p 1.4-5.7 %). The 820 MPa control without damage ran 300 cycles with no broken bond, so every
collapse below is damage. `examples/fatigue/run_calibration.sh` reruns all of it (about 8 h on 4
cores; `LONG=1` adds the 1,200-cycle lattice runs, about 7 h more; `PUB=1` adds the published-law
coupons, about 5 h, and with `LONG=1` its lattice runs, about 11 h).

| Round | Bond law | Coupon law (fit of collapsed runs) | Life / target life |
|---|---|---|---|
| 0 | `cm 0.3 2` | 0.314 (2N)^−0.595 | 0.34-0.39 |
| 1 | `cm 0.3 2.4` | 0.334 (2N)^−0.511 | 0.98-1.18 |
| 2 | `cm 0.26 2.45` | 0.273 (2N)^−0.494 | 0.79-0.95 |
| 3 | `cm 0.28 2.45` | 0.293 (2N)^−0.493 | 0.94-1.09 (7 runs, two packings) |

At 750-900 MPa a second random packing gives lives 8-12 % shorter than the first, in every round.
That spread is the size of the round 3 residuals, so round 3 is calibrated to within the model's scatter.

![Calibration](examples/fatigue/calibration_cm.png)

**Recipe for another alloy or setting.** Start from M = 1.21/(−c) and EF = 0.93 ε′f. Run coupons at
three or four amplitudes giving 50-1000 cycles, then run `calibrate_cm.py --target ε′f c`. One
correction round was enough for both target laws here. g depends on M (1.05-1.11 at M = 2.45,
1.20 at M = 2.0), so the first guess can be a third off in life; k and g also depend on the yield
scatter, packing and hardening, so recheck them when those change. The calibrated bond law is applied unchanged to
lattices of the same alloy and settings.

**The calibrated law in the lattice** (gyroid sheet 0.30, 1,201 particles, R = 0.1, `cm 0.28 2.45`,
400-cycle cap; the strength is 73 MPa):

| σ_max | Collapse | Largest D at 400 | Damage rate, cycles 300-400 | Peak strain, cycle 400 | E_unl, cycle 1 → 400 (GPa) |
|---|---|---|---|---|---|
| 68 MPa | none | 0.38 | 0.0010 / cycle | 5.44 % | 9.25 → 8.46 |
| 70 MPa | none | 0.50 | 0.0013 / cycle | 7.05 % | 8.09 → 7.00 |
| 71 MPa | none | 0.77 | 0.0022 / cycle | 8.58 % | 7.41 → 5.76 |
| 72 MPa | cycle 64 (77 without damage) | 0.27 | — | — | — |

- **No bond broke in 400 cycles at any load.** At 68-71 MPa damage only softens the cell over
  that span. The long runs below follow 71 and 70 MPa to failure or 1,200 cycles.
- **Damage against no damage at 71 MPa, cycle 150:** peak strain 8.31 % vs 8.19 %, E_unl 6.10 vs
  6.29 GPa. The control stops ratcheting (8.19 % at cycle 150, +0.03 % over the last 50 cycles). The
  damaged cell keeps going (+0.12 % per 100 cycles by cycle 400).
- **72 MPa (0.98 of the strength) is ratcheting collapse, not fatigue.** The undamaged cell also
  collapses, at cycle 77; damage brings it forward to 64.

**Long runs to a simulated life** (same cell and law, 1,200-cycle cap; no-damage controls on the
same packing; `examples/fatigue/plot_long_runs.py`, data in `long_runs.csv`):

| Run | Result | First bond broke | Bonds broken | Peak strain at end | E_unl, cycle 1 → end (GPa) |
|---|---|---|---|---|---|
| 71 MPa, damage | **collapse, cycle 438** | cycle 404 | 2 | 14 % | 7.41 → 5.75 (cycle 403) |
| 71 MPa, no damage | runout, 700 cycles | — | 0 | 8.23 % | 7.44 → 6.27 |
| 70 MPa, damage | runout, 1,200 cycles | cycle 639 | 11 | 10.20 % | 8.09 → 5.13 |
| 71 MPa, damage, packing 2 | collapse, cycle 154 | cycle 147 | 1 | 14 % | — |
| 71 MPa, no damage, packing 2 | collapse, cycle 167 | cycle 152 | 1 | 14 % | — |

Each bond has a non-yielding overlay bond (`--nu`) that is removed with it, so the bond count in
`cycles.txt` and `long_runs.csv` falls by 2 per broken bond (earlier versions of this section
counted both).

![Long runs](examples/fatigue/long_runs.png)

- **The 71 MPa life of 438 cycles is fatigue.** Without damage the same cell shakes down: peak
  strain 8.224 % at cycle 438 and 8.227 % at 700, E_unl constant at 6.27 GPa from cycle 400. With
  damage it ratchets slowly (0.003 % per cycle by cycle 400), and its E_unl is 8 % lower (5.75 GPa)
  just before the first failure.
- **The first bond fails by overload, not at D = 1.** At cycle 404 one bond broke while the
  largest D was 0.78 and stayed 0.78; D_sum fell by 0.53 in a cycle that otherwise adds about 0.04,
  so the bond had D ≈ 0.57. Load shed from damaged,
  softened neighbours took them past the 0.35 break strain. The extrapolation from the damage rate
  to D = 1 (cycle ≈ 500) was therefore about 100 cycles late.
- **71 MPa runs away after the first failure; 70 MPa arrests.** At 71 MPa the peak strain jumped
  0.7 % in one cycle, then rose 0.1-0.3 % per cycle (faster each cycle) to collapse 34 cycles later
  with only one more broken bond. At 70 MPa each of 11 broken bonds (cycles 639-1,199) added a step
  that settled again (1.2 % after the first, 0.3 % or less after the others). The first broke by
  overload (D_max unchanged at 0.85); the other ten were the most damaged bond reaching D = 1. The
  cell carries 11 broken bonds at 10.2 % peak strain and
  E_unl 5.13 GPa (−37 %), still stable at 1,200 cycles.
- **Packing 2 at 71 MPa fails by ratcheting.** The control without damage also collapses (cycle
  167); damage brings it forward 13 cycles, with D_max only 0.35. At 0.97 of the strength the
  packing decides between a shakedown (packing 1) and ratcheting collapse (packing 2), so lattice
  lives at these loads need several packings.
- **The lattice life is shorter than the bulk law at the cell's strain.** At its mid-life plastic
  strain range (0.60 %) the bulk law the coupons reproduce gives 4,900 cycles at 71 MPa; the cell
  lasts 438, 11 times shorter. With c = −0.5 that is a local strain range about 3.3 times the cell
  average in the ligaments that fail. (An earlier version gave 33,000 cycles and 9 times: that was
  the bond law `cm 0.28 2.45` evaluated at the cell average, not the bulk law.)
- With the illustrative 316L law the one-cell lattice therefore has a life of a few hundred cycles
  at 0.97 of its strength and more than 1,200 at 0.96. The S-N curve is steep because the slip per
  cycle falls quickly with load (plastic strain range 0.29 % at 68 MPa, 0.65 % at 71 MPa). Lives at
  lower loads need cycle jumping.

**Published LPBF 316L law.** Pelegatti et al., Fatigue Fract. Eng. Mater. Struct.
46 (2023) 2195-2211, doi 10.1111/ffe.13992 (open access), Table 3, own Manson-Coffin fit:
ε_a = (σ′f/E)(2N_f)^b + ε′f (2N_f)^c with σ′f/E = 0.005242, b = −0.0845, **ε′f = 0.66849,
c = −0.5965** (R² 0.917), ε_a the strain amplitude. Material: vertical rods (Concept Laser M2,
island scanning), stress relieved 550 °C 6 h, machined to ASTM E606 dog-bones, density > 99.9 %;
strain control at R = −1, room temperature, ε_a 0.3-1.2 %. That range reaches a plastic amplitude
of about 0.9 % (2N_f ≈ 1,300 at ε_a 1.2 %); the coupons (0.8-2.9 %) extrapolate the law beyond it.
Over the coupon range it gives lives 1.1-1.8 times the illustrative law. Other LPBF 316L data (for
example Kluczyński et al., Materials 13 (2020) 5737, R = 0.1, with heat treatments) show the law
changes with porosity and post-treatment.

**Calibration to the published law** (same coupons, 680-900 MPa, `run_calibration.sh` with `PUB=1`,
about 5 h on 4 cores):

| Round | Bond law | Coupon law, packing 1 | Coupon law, packing 2 | Life / target life |
|---|---|---|---|---|
| 1 | `cm 0.62 2.03` (recipe) | 0.751 (2N)^−0.587 | – | 1.33-1.37 (packing 1) |
| 2 | `cm 0.552 2.0` | 0.661 (2N)^−0.597 | 0.636 (2N)^−0.601 | 0.96-0.99 (packing 1), 0.86-0.89 (packing 2) |

![Calibration to the published law](examples/fatigue/calibration_pub.png)

- **Round 2 reproduces the law.** On packing 1 the coupon fit (ε′f 0.661, c −0.597) is within 1 %
  of the published one (0.668, −0.597), and every life is within 4 %. Packing 2 lives 9-14 %
  shorter, the same packing spread as in the illustrative calibration, so `cm 0.552 2.0` is
  calibrated to within the model's scatter.
- **The recipe got the slope right but not the level.** k = −c·M was 1.17-1.20, as before, so
  M = 1.2/(−c) holds. g = ε′f,coupon/EF was 1.20 at M ≈ 2 against 1.05-1.11 at M = 2.45, so the
  recipe's EF = 0.93 ε′f gave lives 1.33× too long. g depends on M, which is why a correction round
  is needed; the corrected law is EF = 0.83 ε′f.
- **Pool packings with care.** Fitting both packings together gives 0.601 (2N)^−0.586: only
  packing 1 has a 680 MPa point, so the pooled slope is shallower and the intercept lower than
  either packing's. `calibrate_cm.py` then proposes `cm 0.614 1.96`, a step back towards round 1.
  Fit each packing on its own, or run every amplitude on every packing.
- Four round 1 runs (680 MPa, and 750-900 MPa on packing 2) were stopped by a container restart
  before collapse. They are left out of the figure and table; round 1 is judged on the three
  packing 1 failures. The 680 MPa run had reached 1,143 cycles, 1.31 times its target, so it was
  already outside the band.

**The published law in the lattice** (same cells, R = 0.1, 1,200-cycle cap; the controls without
damage are those above; `examples/fatigue/plot_long_runs.py`, data in `long_runs_pub.csv`):

| Run | Published law, `cm 0.552 2.0` | Illustrative law, `cm 0.28 2.45` |
|---|---|---|
| 71 MPa, packing 1 | **collapse, cycle 447**; first bond broke at 415; 2 bonds | collapse, cycle 438; first at 404; 2 bonds |
| 70 MPa, packing 1 | **collapse, cycle 1,067**; first at 610; 14 bonds | runout, 1,200; first at 639; 11 bonds |
| 71 MPa, packing 2 | collapse, cycle 156 (ratcheting) | collapse, cycle 154 (167 without damage) |
| 70 MPa, packing 2 | runout, 1,200; first at 690; 5 bonds; peak strain 8.46 %; E_unl 8.52 → 6.06 GPa | not run |

![Long runs, published law](examples/fatigue/long_runs_pub.png)

- **At the lattice's strain the published law is the more damaging one.** The cells cycle at a
  plastic strain range of 0.43-0.61 %, where the published law gives bulk lives 0.80-0.87 of the
  illustrative one (6,500 against 8,100 cycles at 0.47 %, 4,200 against 4,900 at 0.61 %). The two
  laws cross at about 0.9 %; the coupons (1.5-5.7 %) sit on the other side, where the published law
  gives the longer lives. So 70 MPa on packing 1 now collapses (1,067 cycles, against a runout at
  1,200), while 71 MPa hardly changes (447 against 438).
- **The same sequence as before.** At 71 MPa the first bond (D ≈ 0.57, while D_max stayed 0.735)
  broke by overload at cycle 415, and the cell ratcheted to collapse 32 cycles later (34 before). At
  70 MPa the first bond broke by overload at cycle 610 (D ≈ 0.6, D_max 0.78 unchanged); then the
  most damaged bond reached D = 1 seven times (cycles 733-1,053), each step arresting; then six more
  bonds broke within eight cycles (1,054-1,061), several of them partly damaged ones by overload,
  and the cell collapsed at 1,067. With damage spread over more bonds (lower M), D_max at a given
  cycle is lower than with the illustrative law and D_sum higher (cycle 214 at 71 MPa: 0.35 against
  0.38, and 9.6 against 8.2).
- **Packing 2 at 71 MPa is ratcheting under either law** (156 and 154 cycles; 167 without damage).
  At 70 MPa packing 2 outlasts packing 1: all five of its broken bonds reached D = 1, each step
  arrested, and it runs out at 1,200 cycles with 29 % less unloading stiffness.
- **Against the bulk law** at the cell's own plastic strain range, the cell lives 9.4 times shorter
  at 71 MPa (4,210 against 447 cycles at 0.61 %) and 6.1 times shorter at 70 MPa (6,500 against
  1,067 at 0.47 %): with c = −0.597, a local strain range 3-4 times the cell average.

### 6.2 Ratcheting and fatigue

Under stress control with a tensile mean stress (R = 0.1) two different things can end a run:

- **Ratcheting** is plasticity, not damage. Each cycle leaves a little net plastic strain in the
  direction of the mean stress, so the loop moves to larger strain. The material is not weakened;
  if the increments die out the cell *shakes down* to a closed, repeating loop. If they grow the
  cell stretches until it collapses. It needs a mean stress and loads near the limit load, and
  it is governed by σ_max and the mean stress.
- **Fatigue** is damage. The plastic strain range of each cycle (Δε_p) accumulates damage
  (micro-cracks; here D on the bonds) even at zero mean stress (R = −1, the coupons above). The
  structure loses stiffness, bonds break and a crack grows. It is governed by Δε_p (Coffin-Manson)
  and continues at loads where plasticity alone would shake down.

In the model a run without damage can only ratchet (or break bonds by the monotonic break strain);
a run with damage can do both, and each feeds the other: ratcheting raises the slip per cycle,
damage softens the cell and makes it ratchet. The clean test is the same packing with damage on
and off. At 71 MPa:

![Ratcheting and fatigue](examples/fatigue/ratchet_vs_fatigue.png)

| Run (71 MPa, R 0.1) | Mean strain, cycle 100 → end | E_unl, cycle 100 → end (GPa) | End |
|---|---|---|---|
| Shakedown (packing 1, no damage) | 7.66 → 7.72 % (cycle 700) | 6.30 → 6.27 | runout, 700 |
| Ratcheting (packing 2, no damage) | 7.94 → 9.13 % (cycle 140) → 13.2 % | 6.25 → 5.47 (cycle 140) | collapse, 167 |
| Fatigue (packing 1, damage) | 7.73 → 8.03 % (cycle 403) → 12.8 % | 6.16 → 5.75 (cycle 403) | collapse, 438 |

- **Shakedown:** after about 100 cycles the loop repeats; mean strain and stiffness stop changing.
- **Ratcheting:** the loop keeps the same shape for 100 cycles but walks to larger strain, faster
  each cycle. As the cell stretches its geometry changes, so its unloading stiffness falls too,
  without any damage. A falling stiffness alone therefore does not prove fatigue in a lattice.
- **Fatigue:** for 400 cycles the damaged cell looks like the shakedown run, but it never settles:
  over cycles 300-400 mean strain rises 0.001 % and E_unl falls 0.0016 GPa per cycle (twice that
  by cycle 400), while the control changes 20-50 times less. At cycle 403
  the damaged loop sits to the right of, and leans more than, the undamaged loop. Then the first
  bond breaks (cycle 404) and the cell ratchets to collapse in 34 cycles: fatigue starts the failure and
  ratcheting finishes it. (The published law gives the same picture: first bond at cycle 415,
  collapse at 447.)
- Reading a lattice test the same way: a life that is set by the cycle-1 strain and the mean
  stress, with little change in Δε_p, is ratcheting; a long stable stretch with slowly falling
  stiffness and then a sudden loss is fatigue. Near the strength the two overlap and a packing can
  decide which happens first (section 6.1, packing 2).

## 7. LAMMPS bugs found and patched

All in the BPM package (stable 30 Sep 2026, also in 22 Jul 2025), fixed in
`patches/lammps-bpm-hybrid-history.patch`:

1. **History order under `bond_style hybrid`.** The plastic springs' rest lengths were scrambled
   at the first neighbour-list rebuild (stress 1.28 → 0.58 GPa). Unpatched runs use
   `neigh_modify once yes` instead.
2. **History of other substyles at a bond break:** the overlay's rest lengths were misaligned and
   the solid shattered at failure.
3. **Pairs joined by two bonds:** "Special bond i j not found" errors.
4. **New keyword `break/compression no`:** only stretched bonds break (kept in restart files).
5. **MPI deadlock at the first broken bond** with the `volume/factor` term (`--nu`): only the rank
   that broke the bond entered a communication every rank must join. With the fix a G45 cell on 2
   ranks matches the serial run exactly to 10 % strain.
6. **New keyword `break/triax D REF`:** stress-state dependent break strain (section 5.9).
7. **New keyword `volume/r0 yes`:** the volume term per unit rest length, each bond with its own r0
   (needed by `--poly`; monodisperse runs are bit-identical; kept in restart files).
8. **Per-bond output under `bond_style hybrid`:** `compute bond/local` extras (`b1 b2`, rest length
   and plastic strain) came from the previous bond, because `bond_style hybrid` copied them before
   evaluating the bond; and the plastic style looked bonds up by particle pair only, so it could read
   the overlay bond's slot. Both fixed. Output only: the dynamics never use these values, and runs
   are bit-identical with and without the fix. No result in this repo used the per-bond extras.
9. **New keyword `fatigue/damage cm EF M | pcum A B PTHR`** for `bpm/spring/plastic` (section 6):
   per-bond damage from plastic slip, tension-only softening, failure at D = 1 with the overlay
   bond; kept in restart files.
10. **Per-bond output after `read_restart`:** `bond_style hybrid` did not register its substyles'
   extra values again, so `compute bond/local b1 ...` failed after any restart.

With the patch, rebuilds reproduce the no-rebuild curves to round-off, and `--checkpoint` /
`resume` match an uninterrupted run to 0.03 %.

**Still open:**
- An 18,864-particle block with bond breaking crashed with a segmentation fault on 4 ranks at
  10.5 % strain (not reproduced on a small cell). It was finished in serial from its checkpoint;
  large fracture runs are safest in serial.
- Resuming from a checkpoint works in serial only.

## 8. Open questions and next steps

- **G45 early collapse: largely the FCC lattice.** Random packing moves the collapse to within
  about 1.5 % of the test (section 5.11). Before that, ruled out: periodic block size, break strain, friction, measured wall
  thickness, and cell-to-cell density variation in a periodic block, which makes it worse
  (sections 5.5–5.8). The measured wall scatter (SD 0.032 mm) is below one particle spacing even
  at res 20, so `--density-scatter` models it as a smooth density field. A stress-state
  dependent break strain fits G45 but not G30, P30 or P45 (section 5.9). The finite 5×5×5 cube
  collapses even earlier, at 4–5 %, because the clamped grips concentrate the strain in its
  middle (section 5.10). Still open: (1) the cube with grips free to slide sideways, nearer to
  platens held by friction; (2) a per-particle stress triaxiality and coupon data (shear,
  notched tension) to calibrate it; (3) a µCT scan of a G45 specimen.
- **Post-collapse level.** Cracks open rather than close: contacts carry under 10 % of the stress
  at 15 %, so friction (`--friction`, now available) does not restore the tests' residual load.
- **Resume spread.** With bond breaking, a resumed run departs from an uninterrupted one once
  bonds start to break (up to 19 % of the peak after collapse at res 6). Post-collapse curves are
  one sample from a spread; repeat runs that differ only by round-off would measure it.
- **Finite blocks.** The 5×5×5 G45 cube (bonded grips, uniform and with density scatter 0.09)
  collapses at 4–5 %, earlier than periodic cells; block size is not the cause of the early
  collapse. Next: grips that can slide sideways.
- **Thin walls (G15, P15).** Rebuild with `--thickness-offset` or a µCT scan for the real
  load-bearing wall.
- **Ti-Zr-Nb.** Apply the validated settings (calibrated break strain, tension-only breaking,
  measured bulk curve) to the Ti-Zr-Nb lattices.
- **The 4-rank segfault** in large fracture runs.
- **Fatigue.** Lattice S-N data with the law calibrated to the published LPBF 316L fit
  (`cm 0.552 2.0`, section 6.1; one cell gives 447 and 1,067 cycles at 71 and 70 MPa) over several
  packings (at 0.97 of the strength one packing shakes down and another ratchets to collapse).
  Lower loads need cycle jumping. Larger blocks are needed for a localised collapse band.
