#!/usr/bin/env python3
"""Calibrate the bond fatigue law `fatigue/damage cm EF M` to a bulk Coffin-Manson law
    deps_p / 2 = eps_f' (2 N_f)^c
from solid coupons cycled at R = -1 (meso_tpms.py build --surface solid ... --fatigue --fatigue-r -1
--fatigue-damage cm EF M). EF and M are bond inputs; the coupon's own law (eps_f'_model, c_model) is not
EF and -1/M, because bonds slip unevenly and the coupon fails before the most damaged bond reaches D = 1
everywhere. This script fits the coupon law of each (EF, M) group and proposes the next (EF, M):

    c_model is close to -k / M          ->  M_next  = M  * c_model / c_target
    eps_f'_model is close to g * EF     ->  EF_next = EF * eps_f'_target / eps_f'_model

(life depends on deps_p / EF at a fixed M, so eps_f'_model scales with EF; g can depend on M, so the
step is repeated until the fit matches the target). Runs that did not collapse are listed but not fitted.

    python3 examples/fatigue/calibrate_cm.py --target EPS_F C RUN... [--plot fig.png] [--csv out.csv]
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import meso_fatigue as MF                                    # noqa: E402


def collect(dirs):
    """One row per run: (EF, M), stress amplitude, mid-life plastic strain range, life (None: runout)."""
    out = []
    for d in dirs:
        s = MF.summary(d)
        dmg = s["damage"].split()
        if not dmg or dmg[0] != "cm" or not s["deps_p_mid"] > 0:
            continue
        out.append(dict(run=s["run"], EF=float(dmg[1]), M=float(dmg[2]), smax=s["smax"],
                        deps_p=s["deps_p_mid"], N_f=s["N_f"], cycles_run=s["cycles_run"]))
    return out


def fit(rows):
    """Least-squares Coffin-Manson fit of the collapsed runs: (eps_f', c), or None with fewer than 2."""
    r = [x for x in rows if x["N_f"]]
    if len(r) < 2:
        return None
    x = np.log([2.0 * v["N_f"] for v in r])
    y = np.log([v["deps_p"] / 2 for v in r])
    c, lna = np.polyfit(x, y, 1)
    return float(np.exp(lna)), float(c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", nargs=2, type=float, metavar=("EPS_F", "C"), required=True,
                    help="bulk Coffin-Manson eps_f' and c (c < 0)")
    ap.add_argument("--plot", help="write a log-log strain-life figure")
    ap.add_argument("--csv", help="write the per-run table")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    ef_t, c_t = a.target
    rows = collect(a.runs)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["EF"], r["M"])].append(r)
    print(f"target: deps_p/2 = {ef_t:g} (2N)^{c_t:g}")
    fits = {}
    for (ef, m), g in groups.items():                        # in the order the runs were given
        print(f"\ncm {ef:g} {m:g}:")
        print(f"  {'run':>14} {'MPa':>6} {'deps_p%':>8} {'N_f':>7} {'N_target':>9}")
        for r in sorted(g, key=lambda v: v["smax"]):
            nt = 0.5 * (r["deps_p"] / (2 * ef_t)) ** (1 / c_t)
            r["N_target"] = nt
            nf = str(r["N_f"]) if r["N_f"] else f">{r['cycles_run']}"
            print(f"  {r['run']:>14} {r['smax']:6.0f} {100 * r['deps_p']:8.3f} {nf:>7} {nt:9.0f}")
        f = fit(g)
        if f is None:
            print("  fewer than two collapsed runs: no fit")
            continue
        fits[(ef, m)] = f
        m_next = m * f[1] / c_t
        ef_next = ef * ef_t / f[0]
        print(f"  coupon law: eps_f' {f[0]:.3f}, c {f[1]:.3f}   (k = -c M = {-f[1] * m:.2f}, "
              f"g = eps_f'/EF = {f[0] / ef:.2f})")
        print(f"  next: cm {ef_next:.3g} {m_next:.3g}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, ["run", "EF", "M", "smax", "deps_p", "N_f", "cycles_run", "N_target"])
            w.writeheader()
            w.writerows(rows)
    if a.plot:
        plot(a.plot, groups, fits, ef_t, c_t)


def plot(path, groups, fits, ef_t, c_t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]      # categorical slots, fixed order
    INK, GRID, MUTED = "#333333", "#e3e3e3", "#8a8a8a"
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    n2 = np.logspace(1.5, 3.8, 50)
    ax.plot(n2, 100 * ef_t * n2 ** c_t, color=INK, lw=1.4, ls="--", label=f"target  {ef_t:g} (2N)$^{{{c_t:g}}}$")
    for k, ((ef, m), g) in enumerate(groups.items()):
        col = C[k % len(C)]
        done = [r for r in g if r["N_f"]]
        run = [r for r in g if not r["N_f"]]
        ax.plot([2 * r["N_f"] for r in done], [50 * r["deps_p"] for r in done], "o", ms=7, color=col,
                mec="white", mew=1.5, label=f"cm {ef:g} {m:g}")
        if run:
            ax.plot([2 * r["cycles_run"] for r in run], [50 * r["deps_p"] for r in run], ">", ms=7,
                    color=col, mec="white", mew=1.5)
        if (ef, m) in fits:                                  # fit over the range of its lives
            a, c = fits[(ef, m)]
            x = np.logspace(np.log10(min(2 * r["N_f"] for r in done) / 1.3),
                            np.log10(max(2 * r["N_f"] for r in done) * 1.3), 20)
            ax.plot(x, 100 * a * x ** c, color=col, lw=1.2, alpha=0.7)
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("reversals to collapse, 2N$_f$", fontsize=9, color=INK)
    ax.set_ylabel("plastic strain amplitude, Δε$_p$/2 (%)", fontsize=9, color=INK)
    ax.set_title("Solid 316L coupons, R = −1: coupon law vs target", fontsize=9.5, loc="left", color=INK)
    ax.tick_params(labelsize=8, colors=INK, which="both")
    ax.grid(color=GRID, lw=0.6, which="both")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.text(0.01, 0.01, "▶ runout (no collapse); lines: least-squares fit of each group", transform=ax.transAxes,
            fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
