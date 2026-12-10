# Tutorial: one lattice simulation for many alloys (scaling tests and prediction)

This tutorial shows how to test whether a TPMS lattice result can be reused for other alloys,
and how to predict a new alloy's lattice curve without a new simulation. It uses three scripts:

| Script | What it does | Cost (4 cores) |
|---|---|---|
| `examples/meso_proof.sh` + `meso_proof_analyze.py` | 25 runs: 5 geometries × 5 materials, to 5 % strain | about 6 h |
| `examples/meso_proof_hires.sh` + `meso_proof_hires_analyze.py` | 16 runs: finer resolution and 15 % strain | about 10 h |
| `examples/meso_proof_hardening.sh` + `meso_proof_hardening_analyze.py` | 4 runs: hardening swapped between the alloys | about 2 h |
| `examples/meso_predict.py` | A new alloy's lattice curve from one reference pair of runs | seconds |

## The idea in plain words

**The knockdown factor.** A lattice is weaker than the solid metal it is made of. The
*knockdown* K is how much weaker: K = 0.2 means the lattice carries 20 % of the stress the solid
metal would carry at the same squeeze.

**Why it might be universal.** A gyroid of a weak titanium and a gyroid of a strong titanium
have the same shape. If the shape is the only thing that matters, K is the same for both, as
long as both are compared at the same point of *their own* stress–strain curve: the same
multiple of each alloy's yield strain.

**What that buys.** You simulate each shape once, and every alloy's lattice follows from its
bulk test:

```
lattice stress (strain) = K (strain / yield strain)  ×  alloy stress (strain)
```

**When it fails.** The rule breaks if the shape itself changes how it fails. In our tests, a
primitive lattice of the strong alloy collapsed suddenly near 10 % strain, and the weak alloy's
lattice did not. A follow-up test traced this to the alloy's hardening relative to its yield.
Up to the collapse the rule held. The Poisson ratio also shifts K a little
(up to ~10 % from ν 0.30 to 0.42), so use a reference with the right ν.

## 0. Requirements

The same as the mesoscale model: Python with numpy, scipy and matplotlib, and LAMMPS with the
BPM package (`pip install lammps`). All runs are serial, one core each; the scripts run several
at once (`JOBS=4` by default).

> **Why serial:** the model's workaround for a LAMMPS bond-history bug (`neigh_modify once yes`)
> stops atoms moving between processors, so MPI runs come out wrong (up to 11 % in our test).

> **Why slow:** the runs must load slowly (rate 10⁻⁴ per τ). Loading 5× or 10× faster raised the
> stress after yield by 4 % and 8–9 %, as large as the effects we test.

## 1. The scaling test

```bash
bash examples/meso_proof.sh proof                      # builds and runs 25 cells; re-run to resume
python3 examples/meso_proof_analyze.py proof           # table, proof/proof_results.csv, proof/proof_collapse.png
```

**What is run:**
- Periodic single cells (an infinite lattice, no edge effects), `--res 14`, compressed to 5 %.
- **Materials:**
  - **Test A:** yield / E_s 0.004, 0.007 and 0.010 at ν 0.37.
  - **Test B:** ν 0.30, 0.37 and 0.42 at yield / E_s 0.010.
  - All with hardening H / E_s 0.038.
- **Geometries:** solid; gyroid network, gyroid sheet and primitive network at ρ 0.5; gyroid
  network at ρ 0.3.

**How to read the figure** (`examples/meso_results/proof_collapse.png`):

![scaling proof](../examples/meso_results/proof_collapse.png)

- **Left column:** the solids, stress / yield stress against strain / yield strain.
- **Other columns:** K for each lattice. Lines that lie on top of each other mean the parameter
  of that row (yield in A, ν in B) can be left out of the database.
- **The windows are ±30 %:** a 5 % difference looks small, as it should.

**What we found:**

| | E*/E_s | K at ε_y | K at 2ε_y | K at 4ε_y |
|---|---|---|---|---|
| A: yield varied 2.5× | 0 % | 0.4–4.2 % | 0.2–5.2 % | 1.9–3.7 % |
| B: ν 0.30–0.42 | 4.3–8.2 % | 3.2–7.7 % | 1.6–10.4 % | 1.5–10.6 % |

(Spread = (max − min) / mean across the three materials of each test, for each geometry.)

**One pitfall: the 0.2 % offset yield.** The lattice / solid ratio of the 0.2 % offset yield
drifted by up to 11 %. That isn't physics. The 0.2 % offset is a fixed strain, so it falls at a
different point of each alloy's curve. Always compare lattices at the same *multiple* of the
yield strain.

**The solid comes out softer than requested.** A solid asked for yield / E_s 0.010 gives 0.0088
at 0.2 % offset. The bond yield strains are spread (`--yield-scatter`), which rounds the knee.
Always use the *measured* solid yield, as the scripts do.

## 2. The resolution and large-strain check

```bash
bash examples/meso_proof_hires.sh hires
python3 examples/meso_proof_hires_analyze.py hires proof    # needs the proof runs for the res-14 side
```

![high-resolution check](../examples/meso_results/proof_hires_check.png)

**What we found:**

**Top row: resolution 20 (solid lines) against 14 (dashed), to 5 % strain.**
- **The overlap stays.** The spreads barely change.
- **The primitive network is converged.** K moves by +1–2 %, the same for every alloy.
- **The thin gyroid (ρ 0.3) is not.** K falls by 2–6 %, so use `--res 20` for thin walls.

**Bottom row: to 15 % strain.**
- **Gyroid networks scale all the way.** K agrees within 5 % between the two alloys.
- **The primitive network does not.** The strong alloy peaks at 9.6 % strain and loses half its
  stress by 15 %; the weak alloy keeps hardening.
- **Reason:** the hardening relative to the yield (next section).

### Hardening test: what sets the collapse?

```bash
bash examples/meso_proof_hardening.sh hard           # 4 runs, about 2 h on 4 cores
python3 examples/meso_proof_hardening_analyze.py hard hires
```

The strong alloy has H/σ_y 3.7 and the weak one 9.9, because both use the same hardening. The
test swaps them: the weak alloy gets low hardening (H/σ_y 4.3) and the strong alloy high
hardening (9.6).

![hardening test](../examples/meso_results/proof_hardening.png)

**How to read the figure:** light = weak alloy, dark = strong; dashed = hardening swapped.
- **Middle panel:** the two curves with low H/σ_y (solid dark, dashed light) peak and drop. The
  two with high H/σ_y keep rising.
- **Right panel:** K is the same for all four (within about 6 %) until a cell collapses.

| σ_y/E_s | H/σ_y | Collapse | Peak strain | Stress at 15 % / peak |
|---|---|---|---|---|
| 0.004 | 9.9 | no | – | 1.00 |
| 0.010 | 9.6 | no | – | 1.00 |
| 0.004 | 4.3 | yes | 12.6 % | 0.93 |
| 0.010 | 3.7 | yes | 9.6 % | 0.50 |

**Result:**
- **H/σ_y decides whether the cell collapses;** the threshold is between 4.3 and 9.6.
- **The yield decides when:** the stronger alloy collapses earlier and faster.
- **Ti-Zr-Nb (670 MPa, 2.5 GPa hardening) has H/σ_y 3.7,** so its primitive networks may
  collapse near 10 % strain.

**Two cheap facts used above:**
- **Solids don't depend on resolution:** periodic solids at res 10 and 14 agree within 0.1 %.
- **The output step must be fine** (`--out-every 0.0001`) to resolve the early yield.

## 3. Predict a new alloy

`examples/meso_predict.py` applies the rule to a new alloy. You need one reference pair, a
lattice run and its solid run, with the same ν, resolution and rate. The new alloy can be a
solid run or a measured bulk curve: a CSV of strain (as a fraction) and stress, in any unit.

```bash
# from a measured bulk compression curve (MPa); the lattice comes out in MPa too
python3 examples/meso_predict.py hires/runs/L_nu37_y010__gyrN50 hires/runs/L_nu37_y010__solid \
    --alloy my_alloy_bulk.csv --out my_alloy_gyroid.csv

# measured curves with a noisy start: give the modulus and yield yourself
python3 examples/meso_predict.py REF_LATTICE REF_SOLID --alloy bulk.csv --E 65750 --yield 670

# check a prediction against a simulation of the same alloy
python3 examples/meso_predict.py hires/runs/L_nu37_y004__gyrN50 hires/runs/L_nu37_y004__solid \
    --alloy hires/runs/L_nu37_y010__solid --check hires/runs/L_nu37_y010__gyrN50
```

**How good is it?** We predicted the strong alloy (yield / E_s 0.010) from the weak alloy's
runs (0.004) and compared the prediction with the strong alloy's own simulation:

| Strain | Gyroid network ρ 0.5 | Gyroid network ρ 0.3 | Primitive network ρ 0.5 |
|---|---|---|---|
| 0.2 % | −0.5 % | +0.3 % | −4.1 % |
| 1 % | +1.4 % | +3.5 % | −3.6 % |
| 2 % | +4.5 % | +6.0 % | +1.5 % |
| 5 % | +2.0 % | +2.0 % | +2.7 % |
| 8 % | +2.5 % | +1.2 % | +2.6 % |
| 12 % | +3.7 % | +1.9 % | **+20.5 %** (collapse) |
| 15 % | +4.2 % | +2.5 % | **+131 %** (collapse) |

The prediction is within about 6 % everywhere except after the primitive network's collapse,
which the rule can't see. Check that the reference covers the strains you need: K reaches
strain / ε_y = 17 for the strong-alloy reference and 40 for the weak one. The script returns
nothing (nan) beyond that and reports the covered range.

## 4. How this fits a database

1. **Per geometry:** for each geometry and density, store K(strain / ε_y) from one reference
   run per ν level. Three levels cover Ti alloys (0.30, 0.37, 0.42); interpolate between them.
2. **Per alloy:** a new alloy needs only its bulk stress–strain curve, from the literature or
   one test.
3. **Collapse:** store it as a separate output with two alloy inputs. Hardening / yield
   decides whether a cell collapses (threshold between 4.3 and 9.6 for the primitive network),
   and the yield sets the strain at which it does. Flag predictions for alloys below the
   threshold beyond the stored collapse strain.
4. **Absolute values:** resolution matters (`--res 20` for thin walls, as above), and single
   periodic cells ignore the edges of a finite implant. The 3 × 3 × 3 block in
   `tutorial_mesoscale_animation.md` shows the edge effect.

## Limits

- Single periodic cells. A block of several cells allows more ways to collapse and may collapse
  earlier.
- The hardening test covers the primitive network only, with two H/σ_y levels. The gyroid
  networks did not collapse at H/σ_y 3.7, but lower ratios are untested.
- No fracture: struts bend and yield but never crack. Ti-6Al-4V lattices often crack at
  5–15 % strain.
- Not yet compared with experimental lattice tests.
