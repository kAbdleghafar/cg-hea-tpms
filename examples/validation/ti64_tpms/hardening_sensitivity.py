#!/usr/bin/env python3
"""Which bulk hardening reproduces the measured plateau? Re-applies flatter bulk curves to the existing runs.

    python3 examples/validation/ti64_tpms/hardening_sensitivity.py WORKDIR [--H 0 0.5 1 2 3] [--bulk-yield 1000]

The knockdown K(strain / yield strain) = lattice / solid hardly depends on the hardening before a collapse
(within ~6 % in examples/meso_proof_hardening.sh), so a lattice for a bulk curve with another hardening is
K x that curve. The new bulk curves keep the simulated solid's knee and replace the slope after yield:
    sigma_H(eps) = sigma_solid(eps) - (H_run - H) x max(0, eps - sigma_solid(eps) / E)
in MPa, with the solid rescaled to a 0.2 % yield of --bulk-yield. The measured curves are corrected for
the machine compliance exactly as in compare.py. Writes WORKDIR/hardening_sensitivity.png and prints the
model / test ratio of the stress at 2, 4 and 6 % specimen strain.
"""
import argparse, csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from meso_predict import curve, yield_point, knockdown, predict  # noqa: E402
import compare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--H", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0, 3.0], help="bulk hardening, GPa")
    ap.add_argument("--bulk-yield", type=float, default=1000.0)
    ap.add_argument("--bulk-E", type=float, default=110000.0)
    ap.add_argument("--dense", type=float, default=0.35)
    a = ap.parse_args()
    runs = os.path.join(a.workdir, "runs")
    es, ss = compare.run_curve(os.path.join(runs, "solid"))
    meta = json.load(open(os.path.join(runs, "solid", "meso.json")))
    sy_red, E_red = yield_point(es, ss)
    sc = a.bulk_yield / sy_red
    sol = ss * sc                                                     # solid in MPa
    E = E_red * sc
    H_run = meta["hardening"] * a.bulk_E                               # hardening of the runs, MPa
    geo = {r["surface"][0].upper() + str(round(float(r["design_density"]) * 100)): float(r["printed_density"])
           for r in csv.DictReader(open(os.path.join(HERE, "geometry_A.csv")))}

    # machine compliance from the dense specimens with the model moduli (as in compare.py)
    data, inv = {}, []
    for lab, surf in compare.CASES:
        el, sl = compare.run_curve(os.path.join(runs, lab))
        em, sm = curve(os.path.join(HERE, f"A_{lab}.csv"))
        exp = compare.describe(em, sm, True)
        m = (el >= 1e-4) & (el <= 5e-4)
        E_lat = np.polyfit(el[m], sl[m], 1)[0] / E_red * a.bulk_E
        if geo[lab] >= a.dense:
            inv.append(1 / exp["E"] - 1 / E_lat)
        data[lab] = (surf, el, sl, em, sm, exp)
    C = float(np.mean(inv))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"15": "#9cc3f0", "30": "#4a8fdc", "45": "#0f4a96"}
    styles = {h: ls for h, ls in zip(sorted(a.H), [":", "-.", (0, (5, 2)), (0, (2, 1)), "--", (0, (1, 1))])}
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    print(f"machine compliance {1000 * C:.4f} /GPa; runs used H = {H_run / 1000:g} GPa")
    print(f"{'case':5s} {'H (GPa)':>7s} " + " ".join(f"{'@' + str(p) + '%':>7s}" for p in (2, 4, 6))
          + "   (model / test stress at that specimen strain)")
    for lab, (surf, el, sl, em, sm, exp) in data.items():
        ax = axs[0 if surf == "gyroid" else 1]
        ec = em - exp["e0"] - C * sm
        ax.plot(100 * ec, sm, color=cols[lab[1:]], lw=2.2, label=f"test {lab}, ρ {geo[lab]:.2f}")
        K = knockdown((el, sl), (es, ss))
        for h in sorted(a.H):
            sb = sol - (H_run - 1000 * h) * np.clip(es - sol / E, 0, None)
            ok = es <= el.max()
            p = predict(K, es[ok], sb[ok], E, a.bulk_yield)
            ax.plot(100 * es[ok], p, color=cols[lab[1:]], lw=1.3, ls=styles[h],
                    label=f"model H {h:g} GPa" if lab.endswith("45") else None)
            r = []
            for q in (0.02, 0.04, 0.06):
                mt = np.interp(q, ec, sm) if ec.max() > q else np.nan
                mm = np.interp(q, es[ok], p, right=np.nan)
                r.append(mm / mt)
            print(f"{lab:5s} {h:7g} " + " ".join(f"{v:7.2f}" if np.isfinite(v) else f"{'-':>7s}" for v in r))
    for ax, t in zip(axs, ["Sheet gyroid", "Sheet Schwarz primitive"]):
        ax.set(title=t, xlabel="specimen strain (%), test corrected for machine compliance", ylabel="stress (MPa)",
               xlim=(0, 15))
        ax.set_ylim(bottom=0); ax.grid(color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    fig.text(0.01, 0.01, f"Model = knockdown of the periodic single cell x bulk curve with hardening H (yield "
             f"{a.bulk_yield:g} MPa, E {a.bulk_E / 1000:g} GPa). Machine compliance {1000 * C:.3f} /GPa.",
             fontsize=8.5, color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(a.workdir, "hardening_sensitivity.png"), dpi=130)
    print("wrote", os.path.join(a.workdir, "hardening_sensitivity.png"))


if __name__ == "__main__":
    main()
