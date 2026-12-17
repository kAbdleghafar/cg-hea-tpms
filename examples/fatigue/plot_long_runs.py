#!/usr/bin/env python3
"""Peak strain against cycle for long lattice fatigue runs, with and without damage.

Usage:
  python3 plot_long_runs.py --png long_runs.png --csv long_runs.csv \
      a:L71=DIR a:CL71=DIR a:L70=DIR b:L71s2=DIR b:C71s2=DIR

Each argument is PANEL:NAME=RUN_DIR, where RUN_DIR holds the cycles.txt written by
`meso_fatigue.py run`. Names starting with "C" are runs without damage. Panel "a" and
panel "b" are drawn side by side (two packings). Bond breaks (drops in the bond count
between peaks) are marked on the damage runs.
"""
import argparse
import csv
import os

LABEL = {"L71": "71 MPa, damage", "CL71": "71 MPa, no damage", "L70": "70 MPa, damage",
         "L71s2": "71 MPa, damage", "C71s2": "71 MPa, no damage"}
COLOR = {"L71": "#257de0", "CL71": "#f47230", "L70": "#00b894",      # one colour per entity
         "L71s2": "#257de0", "C71s2": "#f47230"}


def read_peaks(path):
    """Peak rows of a cycles.txt: list of dicts (cycle, strain, bonds, D_max or None)."""
    rows = []
    with open(os.path.join(path, "cycles.txt")) as f:
        for line in f:
            p = line.split()
            if not p or p[0].startswith("#") or p[1] != "peak":
                continue
            rows.append({"cycle": int(p[0]), "strain": float(p[3]), "bonds": int(p[6]),
                         "D_max": float(p[7]) if len(p) > 7 else None})
    return rows


def breaks(rows):
    """Cycles at which the bond count fell, with the number of bonds lost."""
    return [(b["cycle"], a["bonds"] - b["bonds"]) for a, b in zip(rows, rows[1:]) if b["bonds"] < a["bonds"]]


def plot(path, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, GRID, MUTED = "#333333", "#e3e3e3", "#8a8a8a"
    panels = sorted({p for p, _, _ in runs})
    fig, axs = plt.subplots(1, len(panels), figsize=(5.25 * len(panels), 4.0), squeeze=False)
    titles = {"a": "(a) Packing 1: 71 and 70 MPa", "b": "(b) Packing 2: 71 MPa"}
    for ax, pn in zip(axs[0], panels):
        ncol = 0
        for p, name, rows in runs:
            if p != pn:
                continue
            x = [r["cycle"] for r in rows]
            y = [100 * r["strain"] for r in rows]
            ls = "--" if name.startswith("C") else "-"
            ax.plot(x, y, color=COLOR.get(name, INK), lw=2, ls=ls, label=LABEL.get(name, name))
            br = breaks(rows)
            if br:
                ys = {r["cycle"]: 100 * r["strain"] for r in rows}
                ax.plot([c for c, _ in br], [ys[c] for c, _ in br], "o", ms=8, color=COLOR.get(name, INK),
                        mec="white", mew=2)
            if y[-1] >= 13.9:                               # alternate left / right so labels do not collide
                left = ncol % 2 == 0
                ax.annotate(f"collapse, cycle {x[-1]}", (x[-1], y[-1]), xytext=(-8 if left else 8, 6),
                            textcoords="offset points", fontsize=7.5, color=INK, va="bottom",
                            ha="right" if left else "left")
                ncol += 1
        ax.axhline(14, color=MUTED, lw=1, ls=":")
        ax.text(0.01, 13.9, "collapse threshold 14 %", transform=ax.get_yaxis_transform(),
                fontsize=7, color=MUTED, va="top")
        ax.set_ylim(5.5, 15.5)
        ax.set_title(titles.get(pn, pn), fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel("cycle", fontsize=8.5, color=INK)
        ax.set_ylabel("peak strain (%)", fontsize=8.5, color=INK)
        ax.tick_params(labelsize=8, colors=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.79))
    axs[0][0].text(0.99, 0.01, "● bonds broke", transform=axs[0][0].transAxes, fontsize=7, color=MUTED,
                   ha="right")
    fig.suptitle("Gyroid sheet lattice, ρ* 0.30, R 0.1, cm 0.28 2.45 (illustrative 316L law)",
                 fontsize=8, color=MUTED, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="PANEL:NAME=RUN_DIR")
    ap.add_argument("--png")
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    runs = []
    for s in a.runs:
        pn, rest = s.split(":", 1)
        name, d = rest.split("=", 1)
        runs.append((pn, name, read_peaks(d)))
    for pn, name, rows in runs:
        last = rows[-1]
        br = breaks(rows)
        print(f"{name:6s} cycles {last['cycle']:5d}  peak strain {100 * last['strain']:.2f} %  "
              f"bonds lost {rows[0]['bonds'] - last['bonds']:2d}  first break "
              f"{br[0][0] if br else '-'}  D_max {last['D_max'] if last['D_max'] is not None else '-'}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["panel", "run", "cycle", "peak_strain", "bonds", "D_max"])
            for pn, name, rows in runs:
                for r in rows:
                    w.writerow([pn, name, r["cycle"], f"{r['strain']:.6g}", r["bonds"],
                                "" if r["D_max"] is None else f"{r['D_max']:.4g}"])
    if a.png:
        plot(a.png, runs)


if __name__ == "__main__":
    main()
