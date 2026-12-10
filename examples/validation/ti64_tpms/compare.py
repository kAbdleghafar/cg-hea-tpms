#!/usr/bin/env python3
"""Compare the mesoscale Ti-6Al-4V TPMS runs (run_sims.sh) with the measured curves of set A.

    python3 examples/validation/ti64_tpms/compare.py WORKDIR [--bulk-yield 1000] [--bulk CSV --E MPa --yield MPa]

Simulated stress in MPa: by default the periodic solid run is rescaled so that its 0.2 % yield equals
--bulk-yield (MPa), and every lattice by the same factor. With --bulk, a measured bulk curve (strain,
MPa) is used instead through the knockdown K(strain / yield strain) of examples/meso_predict.py.

The measured strain comes from the crosshead, so its elastic part includes the machine's compliance.
Both curves are therefore compared against the INELASTIC strain, strain - (stress / E + offset), with E
the slope of each curve's own loading line (measured: 20-60 % of the first peak; simulated: strain
1e-4 to 5e-4). Writes WORKDIR/validation.png and WORKDIR/validation.csv and prints the table.
"""
import argparse, csv, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from meso_predict import curve, yield_point, knockdown, predict  # noqa: E402

CASES = [("G15", "gyroid"), ("G30", "gyroid"), ("G45", "gyroid"),
         ("P15", "primitive"), ("P30", "primitive"), ("P45", "primitive")]
COL = {"15": "#9cc3f0", "30": "#4a8fdc", "45": "#0f4a96"}


def inelastic(e, s, measured):
    """Inelastic strain and the fitted loading slope (MPa per unit strain)."""
    if measured:
        i = first_peak(e, s)[0]
        m = (np.arange(len(e)) < i) & (s > 0.2 * s[i]) & (s < 0.6 * s[i])
    else:
        m = (e >= 1e-4) & (e <= 5e-4)
    E, b = np.polyfit(e[m], s[m], 1)
    return e - (s - b) / E, E


def first_peak(e, s, drop=0.9, emax=0.3):
    """Index of the first peak: the running maximum before the stress first falls below drop x it."""
    run = np.maximum.accumulate(s)
    below = np.where((s < drop * run) & (e < emax) & (run > 0.2 * s.max()))[0]
    end = below[0] if len(below) else int(np.searchsorted(e, emax))
    return int(np.argmax(s[:max(end, 1)])), (below[0] if len(below) else None)


def describe(e, s, measured):
    ein, E = inelastic(e, s, measured)
    ip, ic = first_peak(e, s)
    y = np.where(ein > 0.002)[0]
    return dict(E=E, ein=ein, sy=float(s[y[0]]) if len(y) else np.nan, peak=float(s[ip]),
                ein_peak=float(ein[ip]), ein_collapse=float(ein[ic]) if ic is not None else np.nan,
                peaked=ic is not None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("workdir")
    ap.add_argument("--bulk-yield", type=float, default=1000.0, help="bulk 0.2 %% yield, MPa (default 1000)")
    ap.add_argument("--bulk", help="measured bulk curve (strain, MPa) instead of the rescaled solid run")
    ap.add_argument("--E", type=float, help="bulk modulus for --bulk, MPa")
    ap.add_argument("--yield", dest="sy", type=float, help="bulk 0.2 %% yield for --bulk, MPa")
    a = ap.parse_args(argv)
    runs = os.path.join(a.workdir, "runs")
    es, ss = curve(os.path.join(runs, "solid"))
    sy_red, E_red = yield_point(es, ss)
    scale = a.bulk_yield / sy_red
    geo = {(r["surface"], round(float(r["design_density"]) * 100)): r
           for r in csv.DictReader(open(os.path.join(HERE, "geometry_A.csv")))}
    rows, plots = [], []
    for lab, surf in CASES:
        run = os.path.join(runs, lab)
        if not os.path.exists(os.path.join(run, "stress_strain.txt")):
            print(f"{lab}: not started"); continue
        el, sl = curve(run)
        if a.bulk:
            K = knockdown((el, sl), (es, ss))
            eb, sb = curve(a.bulk)
            e_sim, s_sim = eb[eb <= el.max()], predict(K, eb[eb <= el.max()], sb[eb <= el.max()], a.E, a.sy)
            ok = np.isfinite(s_sim); e_sim, s_sim = e_sim[ok], s_sim[ok]
        else:
            e_sim, s_sim = el, sl * scale
        sim = describe(e_sim, s_sim, False)
        em, sm = curve(os.path.join(HERE, f"A_{lab}.csv"))
        exp = describe(em, sm, True)
        g = geo[(surf, int(lab[1:]))]
        done = "Total wall" in open(os.path.join(run, "log.lammps")).read()
        rows.append(dict(case=lab, surface=surf, printed_density=float(g["printed_density"]),
                         sim_strain=round(float(el.max()), 4), sim_done=done,
                         exp_yield=exp["sy"], sim_yield=sim["sy"], exp_peak=exp["peak"],
                         sim_peak=sim["peak"] if sim["peaked"] else np.nan, sim_max=float(s_sim.max()),
                         exp_ein_peak=exp["ein_peak"], sim_ein_peak=sim["ein_peak"] if sim["peaked"] else np.nan,
                         exp_ein_collapse=exp["ein_collapse"], sim_ein_collapse=sim["ein_collapse"],
                         exp_E_apparent=exp["E"], sim_E=sim["E"]))
        plots.append((lab, surf, em, sm, exp, e_sim, s_sim, sim))

    hdr = (f"{'case':5s} {'rho':>5s} {'sim eps':>7s} | {'yield exp':>9s} {'sim':>6s} {'ratio':>5s} | "
           f"{'peak exp':>8s} {'sim':>6s} | {'inel. strain at peak exp':>24s} {'sim':>6s} | "
           f"{'collapse exp':>12s} {'sim':>6s}")
    print(f"bulk: {'curve ' + a.bulk if a.bulk else f'solid run rescaled to a 0.2 % yield of {a.bulk_yield:g} MPa'}")
    print(hdr)
    for r in rows:
        f = lambda v, p=0: "-" if not np.isfinite(v) else (f"{v:.{p}f}" if p else f"{v:.0f}")
        print(f"{r['case']:5s} {r['printed_density']:5.3f} {r['sim_strain']:7.3f} | {f(r['exp_yield']):>9s} "
              f"{f(r['sim_yield']):>6s} {f(r['sim_yield'] / r['exp_yield'], 2):>5s} | {f(r['exp_peak']):>8s} "
              f"{f(r['sim_peak']):>6s} | {f(100 * r['exp_ein_peak'], 1):>23s}% {f(100 * r['sim_ein_peak'], 1):>5s}% | "
              f"{f(100 * r['exp_ein_collapse'], 1):>11s}% {f(100 * r['sim_ein_collapse'], 1):>5s}%")
    with open(os.path.join(a.workdir, "validation.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, surf, title in zip(axs, ["gyroid", "primitive"], ["Sheet gyroid", "Sheet Schwarz primitive"]):
        for lab, s_, em, sm, exp, e_sim, s_sim, sim in plots:
            if s_ != surf:
                continue
            c = COL[lab[1:]]
            rho = next(r["printed_density"] for r in rows if r["case"] == lab)
            ax.plot(100 * exp["ein"], sm, color=c, lw=2, label=f"test, printed ρ {rho:.2f}")
            ax.plot(100 * sim["ein"], s_sim, color=c, lw=2, ls="--", label="model")
        ax.set(title=title, xlabel="inelastic strain (%)", ylabel="stress (MPa)", xlim=(-0.5, 20))
        ax.set_ylim(bottom=0); ax.grid(color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, ncol=1, loc="lower right")
    fig.text(0.01, 0.01, "Test: LPBF Ti-6Al-4V 10 mm cubes (doi:10.17632/hmvg6rhfxj.2). Model: periodic single "
             "cell at the printed density, " + (f"bulk curve {os.path.basename(a.bulk)}" if a.bulk else
             f"bulk yield {a.bulk_yield:g} MPa") + ". Inelastic strain removes the machine compliance.",
             fontsize=8.5, color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(a.workdir, "validation.png"), dpi=130)
    print("wrote", os.path.join(a.workdir, "validation.png"))


if __name__ == "__main__":
    main()
