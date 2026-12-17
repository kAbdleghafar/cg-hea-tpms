#!/usr/bin/env python3
"""Figure and table of the fatigue checks (examples/fatigue/run_fatigue_checks.sh OUTDIR):
    python3 examples/fatigue/make_figure.py OUTDIR
writes fatigue_checks.png and fatigue_summary.csv next to this script.
(a) solid coupons, R = -1, cm 0.3 2: largest bond damage per cycle at three stress amplitudes;
(b) gyroid sheet lattice at 68 MPa, R = 0.1: peak strain per cycle without damage, with cm 0.3 2, with
    the cumulative-slip law (pcum 1 1 0.0055) and with accelerated cm 0.1 2; a cross marks collapse;
(c) accelerated cm 0.1 2 at four load levels: peak strain per cycle."""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import meso_fatigue as MF                                    # noqa: E402

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # categorical slots 1-5, fixed order
INK, GRID = "#333333", "#e3e3e3"


def style(ax, title, xl, yl):
    ax.set_title(title, fontsize=9.5, loc="left", color=INK)
    ax.set_xlabel(xl, fontsize=8.5, color=INK)
    ax.set_ylabel(yl, fontsize=8.5, color=INK)
    ax.tick_params(labelsize=8, colors=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def series(out, run, key):
    _, rows, nf = MF.read_cycles(os.path.join(out, run))
    return [r["cycle"] for r in rows], [r.get(key) for r in rows], nf


def main(out):
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    # (a) coupons
    for k, s in enumerate((620, 680, 750)):
        n, d, nf = series(out, f"cpn_{s}", "D_max")
        ax[0].plot(n, d, color=C[k], lw=1.8, label=f"{s} MPa" + (f", collapse at {nf}" if nf else ", no collapse"))
    style(ax[0], "(a) Solid coupons, R = −1, cm 0.3 2", "cycle", "largest bond damage D")
    ax[0].set_ylim(0, 1.05)
    ax[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    # (b) lattice 68 MPa
    runs = [("L68_ctrl", "no damage"), ("L68_cm", "cm 0.3 2"), ("L68_pcum", "pcum"),
            ("A68", "cm 0.1 2")]
    for k, (r, lab) in enumerate(runs):
        if not os.path.isdir(os.path.join(out, r)):
            continue
        n, e, nf = series(out, r, "eps_max")
        e = [100 * v for v in e]
        ax[1].plot(n, e, color=C[k], lw=1.8, label=lab + (f", collapse {nf}" if nf else ""))
        if nf:
            ax[1].plot(n[-1], e[-1], "x", color=C[k], ms=7, mew=2)
    style(ax[1], "(b) Gyroid sheet 0.30, 68 MPa, R = 0.1 (first two overlap)", "cycle", "peak strain (%)")
    ax[1].legend(fontsize=7.5, frameon=False, loc="upper left")
    # (c) accelerated load levels
    for k, s in enumerate((71, 68, 64, 60)):
        r = f"A{s}"
        if not os.path.isdir(os.path.join(out, r)):
            continue
        n, e, nf = series(out, r, "eps_max")
        e = [100 * v for v in e]
        ax[2].plot(n, e, color=C[k], lw=1.8, label=f"{s} MPa" + (f", collapse {nf}" if nf else ""))
        if nf:
            ax[2].plot(n[-1], e[-1], "x", color=C[k], ms=7, mew=2)
    style(ax[2], "(c) cm 0.1 2 (accelerated), R = 0.1", "cycle", "peak strain (%)")
    ax[2].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.text(0.01, 0.005, "Damage parameters illustrative (bulk-like Coffin–Manson ε′f 0.3, c −0.5), not calibrated; "
             "EF 0.1 also cuts bond ductility, so (c) collapses brittly. 316L, RCP res 10, periodic.",
             fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    png = os.path.join(HERE, "fatigue_checks.png")
    fig.savefig(png, dpi=150)
    study = ["cpn_620", "cpn_680", "cpn_750", "L68_ctrl", "L68_cm", "L68_pcum", "A71", "A68", "A64", "A60"]
    rows = [MF.summary(os.path.join(out, d)) for d in study if os.path.exists(os.path.join(out, d, "cycles.txt"))]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(HERE, "fatigue_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {png} and fatigue_summary.csv ({len(rows)} runs)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fatigue_runs")
