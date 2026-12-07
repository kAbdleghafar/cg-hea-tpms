#!/usr/bin/env python3
"""Compare mesoscale plastic runs (meso_tpms.py, periodic) panel by panel, e.g. perfectly plastic
against strain-hardening bonds, with an optional experimental bulk curve on the solid panel.

    python3 examples/meso_plastic_compare.py \
        --run "Solid|perfectly plastic|runs/pp/solid" --run "Solid|hardening|runs/h/solid" ... \
        --experiment examples/experiment/TiZrNb_A1_compression_corrected.csv --E-s 65.75 \
        --out examples/meso_results/meso_hardening

Writes <out>.csv (stress at fixed strains, 0.2 % yield, peak, flow slope at 3-5 %, change of the
cell volume at the last point) and
<out>.png (one panel per specimen, stress in MPa).
"""
import argparse, csv, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import meso_tpms as M

COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]       # categorical slots, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
STRAINS = (0.01, 0.02, 0.04, 0.06, 0.08)


def load(d):
    x = np.loadtxt(os.path.join(d, "stress_strain.txt"), comments="#", ndmin=2)
    return x[:, 1], x[:, 2], x[:, 3]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True, help='"panel|label|run directory"')
    ap.add_argument("--experiment", help="csv: strain, stress_MPa (drawn on the panel named Solid)")
    ap.add_argument("--E-s", type=float, default=65.75, help="GPa, converts stress to MPa")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [r.split("|") for r in a.run]
    panels = list(dict.fromkeys(p for p, _, _ in runs))
    labels = list(dict.fromkeys(l for _, l, _ in runs))
    S = a.E_s * 1000.0                                               # E_s units -> MPa
    rows = []
    for p, l, d in runs:
        e, s, lat = load(d)
        r = dict(specimen=p, model=l)
        for x in STRAINS:
            r[f"MPa_at_{100 * x:g}%"] = round(float(np.interp(x, e, s)) * S, 1) if e[-1] >= x - 1e-3 else ""
        r["yield_0.2%_MPa"] = round(M.yield_stress(os.path.join(d, "stress_strain.txt")) * S, 1)
        r["peak_MPa"] = round(float(s.max()) * S, 1)
        r["strain_at_peak"] = round(float(e[np.argmax(s)]), 4)
        w = (e > 0.03) & (e < 0.05)
        r["slope_3-5%_GPa"] = round(float(np.polyfit(e[w], s[w], 1)[0]) * a.E_s, 2) if w.sum() > 3 else ""
        i = len(e) - 1
        r["cell_dV_at_end_%"] = round(100 * ((1 - e[i]) * (1 + lat[i]) ** 2 - 1), 2)
        rows.append(r)
    with open(a.out + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axs = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.1), squeeze=False)
    for ax, p in zip(axs[0], panels):
        for p2, l, d in runs:
            if p2 != p:
                continue
            e, s, _ = load(d)
            ax.plot(100 * e, s * S, color=COLORS[labels.index(l)], lw=2, label=l)
        if a.experiment and p.lower() == "solid":
            c = np.loadtxt(a.experiment, delimiter=",", comments="#", skiprows=4)
            m = c[:, 0] <= max(load(d)[0].max() for p2, _, d in runs if p2 == p)
            ax.plot(100 * c[m, 0], c[m, 1], color=INK, lw=1.5, ls="--", label="experiment (bulk)")
        ax.set_title(p, fontsize=10)
        ax.set_xlabel("strain (%)")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_ylim(bottom=0)
    axs[0][0].set_ylabel("compressive stress (MPa)")
    h, lab = [], []
    for ax in axs[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh); lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(a.out + ".png", dpi=200, facecolor="white")
    for r in rows:
        print(", ".join(f"{k} {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
