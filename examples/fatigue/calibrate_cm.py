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
    """(a) strain-life of the first and last (EF, M) group against the target; (b) every run's life over
    the target life at its plastic strain range, by group (runouts as lower bounds)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]      # categorical slots, fixed order
    INK, GRID, MUTED = "#333333", "#e3e3e3", "#8a8a8a"
    fmt = FuncFormatter(lambda v, _: f"{v:g}")

    def style(ax, title, xl, yl):
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel(xl, fontsize=8.5, color=INK)
        ax.set_ylabel(yl, fontsize=8.5, color=INK)
        ax.tick_params(labelsize=8, colors=INK, which="both")
        ax.grid(color=GRID, lw=0.6, which="both")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    keys = list(groups)
    col = {k: C[n % len(C)] for n, k in enumerate(keys)}
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    # (a) strain-life, first and last group
    n2 = np.logspace(1.7, 3.6, 50)
    ax[0].plot(n2, 100 * ef_t * n2 ** c_t, color=INK, lw=1.4, ls="--",
               label=f"target  {ef_t:g} (2N)$^{{{c_t:g}}}$")
    for k in dict.fromkeys([keys[0], keys[-1]]):
        g, (ef, m) = groups[k], k
        done = [r for r in g if r["N_f"]]
        run = [r for r in g if not r["N_f"]]
        lab = f"cm {ef:g} {m:g}"
        if k in fits:
            a, c = fits[k]
            lab += f":  {a:.3g} (2N)$^{{{c:.3g}}}$"
            x = np.logspace(np.log10(min(2 * r["N_f"] for r in done) / 1.3),
                            np.log10(max(2 * r["N_f"] for r in done) * 1.3), 20)
            ax[0].plot(x, 100 * a * x ** c, color=col[k], lw=1.2, alpha=0.7)
        ax[0].plot([2 * r["N_f"] for r in done], [50 * r["deps_p"] for r in done], "o", ms=7, color=col[k],
                   mec="white", mew=1.5, label=lab)
        if run:
            ax[0].plot([2 * r["cycles_run"] for r in run], [50 * r["deps_p"] for r in run], ">", ms=7,
                       color=col[k], mec="white", mew=1.5)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax[0].yaxis.set_minor_formatter(NullFormatter())
    ax[0].yaxis.set_major_formatter(fmt)
    ax[0].xaxis.set_major_formatter(fmt)
    style(ax[0], "(a) Strain-life: first guess and calibrated", "reversals to collapse, 2N$_f$",
          "plastic strain amplitude, Δε$_p$/2 (%)")
    ax[0].legend(fontsize=7.5, frameon=False, loc="upper right")
    ax[0].text(0.01, 0.01, "▶ runout (no collapse)", transform=ax[0].transAxes, fontsize=7, color=MUTED)
    # (b) life / target life, every group
    ax[1].axhspan(0.9, 1.1, color=GRID, lw=0)
    ax[1].axhline(1.0, color=INK, lw=1.2, ls="--")
    for n, k in enumerate(keys):
        g = groups[k]
        dx = 1 + 0.025 * (n - (len(keys) - 1) / 2)                        # side by side at one range
        done = [r for r in g if r["N_f"]]
        run = [r for r in g if not r["N_f"]]
        ax[1].plot([100 * r["deps_p"] * dx for r in done], [r["N_f"] / r["N_target"] for r in done], "o",
                   ms=7, color=col[k], mec="white", mew=1.5, label=f"cm {k[0]:g} {k[1]:g}")
        if run:
            ax[1].plot([100 * r["deps_p"] * dx for r in run], [r["cycles_run"] / r["N_target"] for r in run],
                       "^", ms=7, color=col[k], mec="white", mew=1.5)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_ylim(0.3, 1.6)
    ax[1].yaxis.set_major_locator(LogLocator(subs=(0.3, 0.5, 0.7, 1.0, 1.5)))
    ax[1].yaxis.set_minor_formatter(NullFormatter())
    ax[1].yaxis.set_major_formatter(fmt)
    ax[1].xaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
    ax[1].xaxis.set_minor_formatter(NullFormatter())
    ax[1].xaxis.set_major_formatter(fmt)
    style(ax[1], "(b) Life over target life, each run", "plastic strain range, Δε$_p$ (%)",
          "N$_f$ / N$_{target}$")
    ax[1].legend(fontsize=7.5, frameon=False, loc="lower right", ncol=2)
    ax[1].text(0.01, 0.97, "band: ±10 %;  ▲ runout (lower bound)", transform=ax[1].transAxes, fontsize=7,
               color=MUTED, va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
