"""Compare the 3DINVH model runs with the quasi-static test (Zenodo 21704689).

    python3 compare.py DATA_DIR scan=RUN [design=RUN ...] [--out figures/auxetic_compare]

Each RUN needs stress_strain.txt and nu.txt (from inner_nu.py). Stress is converted with
E_s = 190 GPa (the --E-s of the build). DATA_DIR holds mean_INVH3D_quasistatic.txt and
INVH3D_static_sx-inner_nuxy-inner.txt from the dataset.
Writes OUT.png and OUT.csv (stress and Poisson's ratio at fixed strains).
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

E_S_MPA = 190e3
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("data")
p.add_argument("runs", nargs="+", help="label=RUN_DIR")
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "auxetic_compare"))
a = p.parse_args()

ts = np.loadtxt(os.path.join(a.data, "mean_INVH3D_quasistatic.txt"), skiprows=1)
tn = np.loadtxt(os.path.join(a.data, "INVH3D_static_sx-inner_nuxy-inner.txt"))
tn = tn[np.isfinite(tn[:, 1])]

runs = []
for r in a.runs:
    lab, d = r.split("=", 1)
    ss = np.loadtxt(os.path.join(d, "stress_strain.txt"), comments="#")
    nu = np.loadtxt(os.path.join(d, "nu.txt"), comments="#")
    runs.append((lab, ss[:, 1], ss[:, 2] * E_S_MPA, -nu[:, 1], nu[:, 2], nu[:, 3]))

INK, MUTED = "#1f2328", "#6e7781"
COLORS = ["#2a6fdb", "#e07b00", "#1a9e77", "#8250df"]          # fixed order: scan, design, ...
fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for x in ax:
    x.spines[["top", "right"]].set_visible(False)
    x.grid(alpha=0.25, lw=0.6)

ax[0].fill_between(100 * ts[:, 0], ts[:, 1] - ts[:, 2], ts[:, 1] + ts[:, 2], color=MUTED, alpha=0.25, lw=0)
ax[0].plot(100 * ts[:, 0], ts[:, 1], color=INK, lw=2, label="test, mean ± SD")
ax[1].fill_between(100 * tn[:, 0], tn[:, 1] - tn[:, 2], tn[:, 1] + tn[:, 2], color=MUTED, alpha=0.25, lw=0)
ax[1].plot(100 * tn[:, 0], tn[:, 1], color=INK, lw=2, label="test (DIC, inner region)")
for c, (lab, e, s, ez, nx, ny) in zip(COLORS, runs):
    ax[0].plot(100 * e, s, color=c, lw=2, label=f"model, {lab}")
    ax[1].plot(100 * ez, nx, color=c, lw=2, label=f"model, {lab}: x")
    ax[1].plot(100 * ez, ny, color=c, lw=2, ls="--", label=f"model, {lab}: y")
emax = max(e.max() for _, e, *_ in runs)
vis = ts[:, 0] <= emax
ymax = max([(ts[vis, 1] + ts[vis, 2]).max()] + [s.max() for _, e, s, *_ in runs])
ax[0].set(xlim=(0, 100 * emax + 0.5), ylim=(0, 1.15 * ymax), xlabel="strain (%)", ylabel="stress (MPa)",
          title="Stress vs strain, 316L 3D re-entrant lattice")
ax[1].axhline(0, color=MUTED, lw=0.8)
ax[1].set(xlim=(0, 100 * max(r[3].max() for r in runs) + 0.5), ylim=(-0.25, 0.15), xlabel="axial strain of inner region (%)",
          ylabel="Poisson's ratio", title="Poisson's ratio of the inner region")
ax[0].legend(frameon=False, fontsize=8)
ax[1].legend(frameon=False, fontsize=8, ncol=2)
fig.text(0.01, -0.03, "Model: no bond breaking; assumed 316L: E 190 GPa, ν 0.3, σy 500 MPa, hardening H 1.1 GPa unless labelled. "
         "Test strain is not compliance-corrected.", fontsize=7.5, color=MUTED)
fig.savefig(a.out + ".png", dpi=150, bbox_inches="tight")

grid = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
with open(a.out + ".csv", "w") as f:
    f.write("strain,test_MPa,test_sd," + ",".join(f"{r[0]}_MPa" for r in runs) + ",test_nu,"
            + ",".join(f"{r[0]}_nu_x,{r[0]}_nu_y" for r in runs) + "\n")
    for g in grid:
        row = [g, np.interp(g, ts[:, 0], ts[:, 1]), np.interp(g, ts[:, 0], ts[:, 2])]
        row += [np.interp(g, e, s) if g <= e.max() + 1e-3 else np.nan for _, e, s, *_ in runs]
        row += [np.interp(g, tn[:, 0], tn[:, 1])]
        for _, e, s, ez, nx, ny in runs:
            row += [np.interp(g, ez, nx), np.interp(g, ez, ny)] if g <= ez.max() + 1e-3 else [np.nan, np.nan]
        f.write(",".join(f"{v:.4g}" for v in row) + "\n")
print(open(a.out + ".csv").read())
