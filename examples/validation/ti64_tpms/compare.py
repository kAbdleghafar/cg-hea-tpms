#!/usr/bin/env python3
"""Compare the mesoscale Ti-6Al-4V TPMS runs (run_sims.sh) with the measured curves of set A.

    python3 examples/validation/ti64_tpms/compare.py WORKDIR [--bulk-yield 1000] [--bulk CSV --E MPa --yield MPa]

Simulated stress in MPa: by default the periodic solid run is rescaled so that its 0.2 % yield equals
--bulk-yield (MPa), and every lattice by the same factor. With --bulk, a measured bulk curve (strain,
MPa) is used instead through the knockdown K(strain / yield strain) of examples/meso_predict.py.

The measured strain comes from the crosshead, so its elastic part includes the machine's compliance.
Two ways around it:
- Inelastic strain, strain - (stress / E + offset), with E the slope of each curve's own loading line
  (measured: 20-60 % of the first peak; simulated: strain 1e-4 to 5e-4). Independent of any modulus.
- Specimen strain, with the machine compliance taken from the model: every specimen was tested on the
  same machine with the same height and cross-section, so 1/E_apparent = 1/E_lattice + C with one C.
  C is fitted from the specimens with printed density >= --dense (default 0.35), using the model's
  lattice modulus (bulk modulus x the simulated elastic slope); its scatter tests the model's stiffness.
  The measured curves are then corrected: specimen strain = crosshead strain - offset - C x stress.
Writes WORKDIR/validation.png and WORKDIR/validation.csv and prints the table.
"""
import argparse, csv, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from meso_predict import curve, yield_point, knockdown, predict  # noqa: E402

CASES = [("G15", "gyroid"), ("G30", "gyroid"), ("G45", "gyroid"),
         ("P15", "primitive"), ("P30", "primitive"), ("P45", "primitive")]
COL = {"15": "#9cc3f0", "30": "#4a8fdc", "45": "#0f4a96"}


def run_file(run):
    """The longest stress-strain record of a run directory: stress_strain.txt, or a partial curve saved from
    an interrupted run (stress_strain.partial<N>.txt) if longer. None if there is none."""
    import glob
    best, n = None, 0
    for p in [os.path.join(run, "stress_strain.txt")] + sorted(glob.glob(os.path.join(run, "stress_strain.partial*.txt"))):
        if os.path.exists(p):
            k = len(np.loadtxt(p, comments="#", ndmin=2))
            if k > n:
                best, n = p, k
    return best


def run_curve(run):
    """Strain and stress (E_s units) of a run directory from run_file(); notes when a partial curve is used."""
    p = run_file(run)
    if p is None:
        raise FileNotFoundError(f"{run}: no stress-strain record")
    if not p.endswith("stress_strain.txt"):
        print(f"note: {os.path.basename(run)} from the partial curve {os.path.basename(p)}")
    d = np.loadtxt(p, comments="#", ndmin=2)
    return d[:, 1], d[:, 2]


def inelastic(e, s, measured):
    """Inelastic strain, the fitted loading slope (MPa per unit strain) and the strain offset."""
    if measured:
        i = first_peak(e, s)[0]
        m = (np.arange(len(e)) < i) & (s > 0.2 * s[i]) & (s < 0.6 * s[i])
    else:
        m = (e >= 1e-4) & (e <= 5e-4)
    E, b = np.polyfit(e[m], s[m], 1)
    return e - (s - b) / E, E, -b / E


def first_peak(e, s, drop=0.9, emax=0.3):
    """Index of the first peak: the running maximum before the stress first falls below drop x it."""
    run = np.maximum.accumulate(s)
    below = np.where((s < drop * run) & (e < emax) & (run > 0.2 * s.max()))[0]
    end = below[0] if len(below) else int(np.searchsorted(e, emax))
    return int(np.argmax(s[:max(end, 1)])), (below[0] if len(below) else None)


def describe(e, s, measured):
    ein, E, e0 = inelastic(e, s, measured)
    ip, ic = first_peak(e, s)
    y = np.where(ein > 0.002)[0]
    return dict(E=E, e0=e0, ein=ein, sy=float(s[y[0]]) if len(y) else np.nan, peak=float(s[ip]),
                ein_peak=float(ein[ip]), ein_collapse=float(ein[ic]) if ic is not None else np.nan,
                peaked=ic is not None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("workdir")
    ap.add_argument("--bulk-yield", type=float, default=1000.0, help="bulk 0.2 %% yield, MPa (default 1000)")
    ap.add_argument("--bulk", help="measured bulk curve (strain, MPa) instead of the rescaled solid run")
    ap.add_argument("--E", type=float, help="bulk modulus for --bulk, MPa")
    ap.add_argument("--yield", dest="sy", type=float, help="bulk 0.2 %% yield for --bulk, MPa")
    ap.add_argument("--bulk-E", type=float, default=110000.0, help="bulk modulus for the lattice moduli, MPa")
    ap.add_argument("--dense", type=float, default=0.35, help="printed density above which specimens set C")
    ap.add_argument("--compliance", type=float, help="machine compliance C in 1/GPa instead of fitting it")
    a = ap.parse_args(argv)
    runs = os.path.join(a.workdir, "runs")
    es, ss = run_curve(os.path.join(runs, "solid"))
    try:
        sy_red, E_red = yield_point(es, ss)
        scale = a.bulk_yield / sy_red
    except ValueError:                                   # solid run not yet past yield: scale by modulus
        m = (es >= 1e-4) & (es <= 5e-4)
        E_red = np.polyfit(es[m], ss[m], 1)[0]
        scale = a.bulk_E / E_red
        print("note: the solid run has not reached its yield yet; stresses scaled by the bulk modulus")
    geo = {(r["surface"], round(float(r["design_density"]) * 100)): r
           for r in csv.DictReader(open(os.path.join(HERE, "geometry_A.csv")))}
    rows, plots = [], []
    for lab, surf in CASES:
        run = os.path.join(runs, lab)
        if run_file(run) is None:
            print(f"{lab}: not started"); continue
        el, sl = run_curve(run)
        if a.bulk:
            K = knockdown((el, sl), (es, ss))
            eb, sb = curve(a.bulk)
            e_sim, s_sim = eb[eb <= el.max()], predict(K, eb[eb <= el.max()], sb[eb <= el.max()], a.E, a.sy)
            ok = np.isfinite(s_sim); e_sim, s_sim = e_sim[ok], s_sim[ok]
        else:
            e_sim, s_sim = el, sl * scale
        sim = describe(e_sim, s_sim, False)
        m = (el >= 1e-4) & (el <= 5e-4)
        E_lat = np.polyfit(el[m], sl[m], 1)[0] / E_red * a.bulk_E          # model lattice modulus, MPa
        em, sm = curve(os.path.join(HERE, f"A_{lab}.csv"))
        exp = describe(em, sm, True)
        g = geo[(surf, int(lab[1:]))]
        log = os.path.join(run, "log.lammps")
        done = os.path.exists(log) and "Total wall" in open(log).read()
        rows.append(dict(case=lab, surface=surf, printed_density=float(g["printed_density"]),
                         sim_strain=round(float(el.max()), 4), sim_done=done,
                         exp_yield=exp["sy"], sim_yield=sim["sy"], exp_peak=exp["peak"],
                         sim_peak=sim["peak"] if sim["peaked"] else np.nan, sim_max=float(s_sim.max()),
                         exp_ein_peak=exp["ein_peak"], sim_ein_peak=sim["ein_peak"] if sim["peaked"] else np.nan,
                         exp_ein_collapse=exp["ein_collapse"], sim_ein_collapse=sim["ein_collapse"],
                         exp_E_apparent=exp["E"], model_E=E_lat))
        plots.append((lab, surf, em, sm, exp, e_sim, s_sim, sim))

    inv = {r["case"]: 1 / r["exp_E_apparent"] - 1 / r["model_E"] for r in rows}        # 1/MPa
    dense = [inv[r["case"]] for r in rows if r["printed_density"] >= a.dense]
    C = a.compliance / 1000 if a.compliance is not None else float(np.mean(dense))
    for r in rows:
        r["one_over_Eapp_minus_one_over_Emodel_perGPa"] = 1000 * inv[r["case"]]
        r["implied_E"] = 1 / (1 / r["exp_E_apparent"] - C) if 1 / r["exp_E_apparent"] > C else np.inf
    print(f"machine compliance C = {1000 * C:.4f} 1/GPa" + ("" if a.compliance is not None else
          f" (mean of {len(dense)} specimens with printed density >= {a.dense}, sd {1000 * np.std(dense):.4f})"))
    print(f"{'case':5s} {'rho':>5s} {'E model':>8s} {'E apparent':>10s} {'1/Eapp-1/Emod':>13s} {'E implied':>9s}  (GPa)")
    for r in rows:
        print(f"{r['case']:5s} {r['printed_density']:5.3f} {r['model_E'] / 1000:8.1f} {r['exp_E_apparent'] / 1000:10.2f} "
              f"{r['one_over_Eapp_minus_one_over_Emodel_perGPa']:13.4f} {r['implied_E'] / 1000:9.1f}")
    print()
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
            ax.plot(100 * (em - exp["e0"] - C * sm), sm, color=c, lw=2, label=f"test, printed ρ {rho:.2f}")
            ax.plot(100 * e_sim, s_sim, color=c, lw=2, ls="--", label="model")
        ax.set(title=title, xlabel="specimen strain (%), test corrected for machine compliance",
               ylabel="stress (MPa)", xlim=(0, 20))
        ax.set_ylim(bottom=0); ax.grid(color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, ncol=1, loc="lower right")
    fig.text(0.01, 0.01, "Test: LPBF Ti-6Al-4V 10 mm cubes (doi:10.17632/hmvg6rhfxj.2). Model: periodic single "
             "cell at the printed density, " + (f"bulk curve {os.path.basename(a.bulk)}" if a.bulk else
             f"bulk yield {a.bulk_yield:g} MPa") + f". Machine compliance {1000 * C:.3f} /GPa, fitted with the "
             "model's moduli of the dense specimens.",
             fontsize=8.5, color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(a.workdir, "validation.png"), dpi=130)
    print("wrote", os.path.join(a.workdir, "validation.png"))


if __name__ == "__main__":
    main()
