# Validation data: LPBF Ti-6Al-4V TPMS lattices

Two open datasets, both CC BY 4.0, converted to clean CSVs by `prepare.py`. The original
spreadsheets are not copied here. Download them from Mendeley Data and run:

```bash
python3 examples/validation/ti64_tpms/prepare.py Data.xlsx Data_.xlsx
```

| Set | Source | What it has |
|---|---|---|
| **A** | *Decoupling the Effects of Topology, Density and Residual Stress on Energy Absorption of LPBF Fabricated Ti-6Al-4V TPMS Lattices*, Mendeley Data V2 (2026), [doi:10.17632/hmvg6rhfxj.2](https://doi.org/10.17632/hmvg6rhfxj.2) | Sheet gyroid, Schwarz primitive and Split-P lattices, design density 0.15 / 0.30 / 0.45, 10 mm cubes, compression to about 55 %. Also gives designed and printed wall thickness and density. |
| **B** | *Computational Study of Residual Stress Development and Dimensional Deviations in LPBF-fabricated Ti-6Al-4V TPMS Lattice Structures*, Mendeley Data V2 (2026), [doi:10.17632/sp6s9s44mg.2](https://doi.org/10.17632/sp6s9s44mg.2) | Gyroid, diamond and primitive lattices, 20 % density, built at 0° / 30° / 45°, as printed (AP) and heat treated (HT). |

![data A](ti64_tpms_data.png)

## Files

| File | Content |
|---|---|
| `A_<G|P|SP><15|30|45>.csv` | Set A: strain (fraction), stress (MPa). G = gyroid, P = Schwarz primitive, SP = Split-P; the number is the design density in %. |
| `geometry_A.csv` | Set A: design and printed wall thickness (mm) and density for gyroid and primitive. |
| `B_<AP|HT>_<G|D|P>_<0|30|45>.csv` | Set B: strain (fraction), stress (MPa). G / D / P = gyroid / diamond / primitive; the last number is the build angle in degrees. |
| `prepare.py` | Rebuilds the CSVs from the two downloaded spreadsheets. |
| `run_sims.sh`, `compare.py` | Model runs at the printed densities (periodic single cells and the solid) and the comparison with set A: `validation.png`, `validation.csv`. |
| `hardening_sensitivity.py` | Re-applies flatter bulk curves to the same runs through the knockdown. |
| `run_checks.sh`, `checks.py` | Follow-up runs (bulk hardening 1 GPa, 2×2×2 blocks, bond breaking) and their analysis: `checks.png`, `checks.csv`. |
| `run_one.sh` | Runs or resumes one run directory (used by both run scripts). |
| `figures/` | Results of these scripts (plots and tables), discussed in the main README under *Validation*. |

## What `prepare.py` corrects in set A

- **Strain:** the sheet's "strain" column is crosshead displacement in mm. The specimens are 10 mm
  cubes, so strain = displacement / 10. Both checks agree:
  - peak stress × 100 mm² equals the sheet's peak force;
  - mass (energy absorbed / specific energy absorbed) equals printed density × 1 cm³ × 4.43 g/cm³.
- **Labels:** checked against the peak-force table.
  - The third column, labelled G45, is G15.
  - The columns labelled SP30 and SP45 are swapped.
  - "SD" in the spreadsheet is the Schwarz primitive, matching the geometry table.

## Things to know before comparing

- **The strain comes from the crosshead.** The elastic slope includes the machine's compliance, so
  it is far too soft. Compare peak stress, the plateau and the strain at collapse (minus the elastic
  part), not the modulus.
- **Printed lattices are much denser than designed.** For example, gyroid at design 0.15 prints at
  0.246 (`geometry_A.csv`). Simulate the printed density, or apply the measured wall change with
  `--thickness-offset`.
- **Cell size is not given.** The designed wall thicknesses fit a sheet gyroid with a cell of
  1.9–2.1 mm (about 5 cells across the cube) and a sheet primitive of 2.4–2.9 mm. A periodic-cell
  prediction (knockdown × bulk curve) does not depend on the cell size; defect sizes in µm do.
- **No bulk curve in either set.** Use a bulk LPBF Ti-6Al-4V compression curve in the same heat
  treatment. Set A's surface roughness equals set B's heat-treated and sand-blasted values, so set A
  is probably heat treated too (set B: 670 °C, 4.5 h).
- **Set B fractures at 1–2 % strain** (as printed) or just after the peak (heat treated). The
  mesoscale model has no fracture, so set B is useful for peak stress only.
- **Collapse.** Sheet gyroid and primitive at design 0.30 / 0.45 peak and then drop suddenly at
  12–17 % crosshead strain. This fits the hardening test: Ti-6Al-4V hardens little relative to its
  yield (H/σ_y about 3–4).
