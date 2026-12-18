#!/usr/bin/env python3
"""Ratcheting against fatigue in the gyroid sheet lattice at 71 MPa (FINDINGS 6.2).

Usage:
  python3 plot_ratchet_vs_fatigue.py --png ratchet_vs_fatigue.png \
      --shakedown RUN_CL71 --ratchet RUN_C71s2 --fatigue RUN_L71

Three runs at the same load, R = 0.1:
  shakedown  packing 1, no damage: the strain settles, the loop closes and repeats
  ratchet    packing 2, no damage: the loop keeps moving to larger strain until collapse
  fatigue    packing 1, damage (cm 0.28 2.45): the same cell as the shakedown run, but damage
             stops it settling, bonds break, and it collapses
(a) mean strain per cycle, (b) unloading stiffness, (c) loops of the ratcheting run,
(d) loops of the fatigue run with the shakedown loop for reference.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import meso_fatigue as MF  # noqa: E402

INK, GRID, MUTED = "#333333", "#e3e3e3", "#8a8a8a"
HUE = {"shakedown": "#00b894", "ratchet": "#f47230", "fatigue": "#257de0"}     # one colour per case
NAME = {"shakedown": "shakedown (P1, no damage)", "ratchet": "ratcheting (P2, no damage)",
        "fatigue": "fatigue (P1, damage)"}


def loops(d, cycles):
    """Stress-strain loop of each requested cycle (valley of the cycle before -> peak -> valley)."""
    meta, rows, _ = MF.read_cycles(d)
    fat = meta.get("fatigue", {})
    gpa = fat.get("E_s_GPa") or (meta.get("units") or {}).get("E_s_GPa")
    sc = 1000.0 * gpa if gpa else 1.0
    ss = np.loadtxt(os.path.join(d, "stress_strain.txt"), comments="#", ndmin=2)
    valley = {}
    for line in open(os.path.join(d, "cycles.txt")):
        w = line.split()
        if w and not w[0].startswith("#") and w[1] == "valley":
            valley[int(w[0])] = int(w[2])
    out = {}
    for c in cycles:
        lo, hi = valley.get(c - 1, 0), valley.get(c)
        if hi is None:
            continue
        m = (ss[:, 0] >= lo) & (ss[:, 0] <= hi)
        out[c] = (100 * ss[m, 1], ss[m, 2] * sc)
    return out


def shade(hex_color, t):
    """Mix a hue with white: t = 1 the full hue, t = 0.3 a light tint (sequential, one hue)."""
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - t * (1 - rgb))


def plot(path, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.6))

    def style(a, title, xl, yl):
        a.set_title(title, fontsize=9.5, loc="left", color=INK)
        a.set_xlabel(xl, fontsize=8.5, color=INK)
        a.set_ylabel(yl, fontsize=8.5, color=INK)
        a.tick_params(labelsize=8, colors=INK)
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    data = {k: MF.read_cycles(d) for k, d in runs.items()}
    for k in ("shakedown", "ratchet", "fatigue"):
        _, rows, nf = data[k]
        cyc = [r["cycle"] for r in rows if "eps_min" in r]
        mean = [50 * (r["eps_max"] + r["eps_min"]) for r in rows if "eps_min" in r]
        eu = [r["E_unl"] for r in rows if "E_unl" in r]
        ls = "--" if k == "shakedown" else "-"
        ax[0, 0].plot(cyc, mean, color=HUE[k], lw=2, ls=ls, label=NAME[k])
        ax[0, 1].plot(cyc, eu, color=HUE[k], lw=2, ls=ls, label=NAME[k])
        end = f"collapse, cycle {nf}" if nf else f"steady, {cyc[-1]} cycles"
        ax[0, 0].annotate(end, (cyc[-1], mean[-1]), xytext=(-6, 6) if nf else (0, 6),
                          textcoords="offset points", fontsize=7.5, color=INK,
                          ha="right" if nf else "right", va="bottom")
    _, rows, _ = data["fatigue"]
    first = next(r["cycle"] for r in rows if r["broken_bonds"] > 0)
    for a in ax[0]:
        a.axvline(first, color=MUTED, lw=1, ls=":")
    ax[0, 0].text(first + 8, 5.6, f"first bond breaks\n(fatigue run, cycle {first})", fontsize=7, color=MUTED)
    style(ax[0, 0], "(a) Mean strain per cycle (colours as in b)", "cycle", "mean strain (%)")
    style(ax[0, 1], "(b) Unloading stiffness", "cycle", "E_unl (GPa)")
    ax[0, 1].legend(fontsize=7.5, frameon=False, loc="lower right", handlelength=1.4)
    ax[0, 0].set_ylim(5.3, 14.5)

    for a, k, cs, title in ((ax[1, 0], "ratchet", (2, 50, 100, 140, 147),
                             "(c) Ratcheting: the loop walks to larger strain"),
                            (ax[1, 1], "fatigue", (2, 403, 415, 427, 437),
                             "(d) Fatigue: the same cell would settle; damage keeps it going")):
        lp = loops(runs[k], cs)
        for n, c in enumerate(cs):
            if c in lp:
                e, s = lp[c]
                a.plot(e, s, color=shade(HUE[k], 0.3 + 0.7 * n / (len(cs) - 1)), lw=1.6)
                a.annotate(f"{c}", (e.max(), s.max()), xytext=(0, 4), textcoords="offset points",
                           fontsize=7.5, color=INK, ha="center", va="bottom")
        style(a, title, "strain (%)", "stress (MPa)")
        a.set_xlim(5, 14.5)
        a.set_ylim(-3, 96)
        a.text(0.99, 0.03, "numbers: cycle", transform=a.transAxes, fontsize=7, color=MUTED, ha="right")
    e, s = loops(runs["shakedown"], (403,))[403]
    ax[1, 1].plot(e, s, color=HUE["shakedown"], lw=1.6, ls="--", label="no damage, cycle 403")
    ax[1, 1].plot([], [], color=HUE["fatigue"], lw=1.6, label="damage")
    ax[1, 1].legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
    fig.suptitle("Gyroid sheet lattice ρ* 0.30, σ_max 71 MPa (0.97 of strength), R 0.1; P1, P2: packings 1 and 2", fontsize=8,
                 color=MUTED, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shakedown", required=True)
    ap.add_argument("--ratchet", required=True)
    ap.add_argument("--fatigue", required=True)
    ap.add_argument("--png", default="ratchet_vs_fatigue.png")
    a = ap.parse_args(argv)
    plot(a.png, dict(shakedown=a.shakedown, ratchet=a.ratchet, fatigue=a.fatigue))


if __name__ == "__main__":
    main()
