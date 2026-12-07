#!/usr/bin/env python3
"""
meso_summary.py - summarise a meso_tpms.py campaign: E*/E_s per geometry and density,
Gibson-Ashby fits (E*/E_s = C rho^m) and a figure, optionally with reference points
(e.g. MD values of E/E_bulk) from a CSV with columns architecture,phase,rho,E_rel.

  python3 examples/meso_summary.py meso_all --md examples/meso_results/md_TiZrNb_40nm.csv \
          --out examples/meso_results --fit 0.002 0.01
"""
import argparse, csv, glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import meso_tpms as M

NAMES = {"gyroid": "Gyroid", "diamond": "Diamond", "primitive": "Primitive", "neovius": "Neovius",
         "iwp": "IWP", "fischer": "Fischer-Koch S", "frd": "FRD"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="folder written by `meso_tpms.py all`")
    ap.add_argument("--md", help="reference CSV: architecture,phase,rho,E_rel")
    ap.add_argument("--fit", nargs=2, type=float, default=(0.002, 0.01))
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, Eref = [], None
    for p in sorted(glob.glob(os.path.join(a.root, "*", "stress_strain.txt"))):
        m = json.load(open(os.path.join(os.path.dirname(p), "meso.json")))
        E, r2, nu, _ = M.fit(p, *a.fit)
        if m["surface"] == "solid":
            Eref = E
        rows.append(dict(surface=m["surface"], phase=m["phase"], rho=m["density"],
                         rho_target=m.get("density_target") or 1.0, E=E, R2=r2, nu=nu,
                         res=m["res"], erate=m["erate"], particles=m["n_particles"]))
    if Eref is None:
        sys.exit("no solid reference block in " + a.root)
    for r in rows:
        r["E_rel"] = r["E"] / Eref
    lat = [r for r in rows if r["surface"] != "solid"]
    with open(os.path.join(a.out, "meso_moduli.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["surface", "phase", "rho_target", "rho", "E_rel", "E", "R2", "nu", "res",
                                          "erate", "particles"])
        w.writeheader()
        for r in sorted(lat, key=lambda r: (r["surface"], r["phase"], r["rho"])):
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    fits = []
    for s in NAMES:
        for ph in ("network", "sheet"):
            pts = sorted((r["rho"], r["E_rel"], r["rho_target"]) for r in lat if r["surface"] == s and r["phase"] == ph)
            if len(pts) < 2:
                continue
            x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
            mexp, lnC = np.polyfit(x, y, 1)
            fits.append(dict(surface=s, phase=ph, C=np.exp(lnC), m=mexp,
                             **{f"E_rel_{int(round(100 * p[2]))}": p[1] for p in pts}))
    with open(os.path.join(a.out, "meso_gibson_ashby.csv"), "w", newline="") as f:
        keys = sorted({k for d in fits for k in d}, key=lambda k: (k not in ("surface", "phase", "C", "m"), k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in d.items()} for d in fits)
    print(f"solid reference E = {Eref:.4f} E_s (platen-clamped block)")
    print(f"{'architecture':26s} {'rho 0.4':>8s} {'0.5':>7s} {'0.6':>7s} {'C':>7s} {'m':>6s}")
    for d in fits:
        v = [d.get(f"E_rel_{k}", float("nan")) for k in (40, 50, 60)]
        print(f"{NAMES[d['surface']] + ' ' + d['phase']:26s} {v[0]:8.3f} {v[1]:7.3f} {v[2]:7.3f} "
              f"{d['C']:7.3f} {d['m']:6.2f}")
    md = []
    if a.md:
        md = [dict(r, rho=float(r["rho"]), E_rel=float(r["E_rel"])) for r in csv.DictReader(open(a.md))]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    for ax, ph in zip(axs, ("network", "sheet")):
        for c, s in zip(cols, NAMES):
            pts = sorted((r["rho"], r["E_rel"]) for r in lat if r["surface"] == s and r["phase"] == ph)
            if pts:
                ax.plot(*zip(*pts), "-o", color=c, lw=2, ms=6, label=NAMES[s])
            ref = sorted((r["rho"], r["E_rel"]) for r in md if r["architecture"] == s and r["phase"] == ph)
            if ref:
                ax.plot(*zip(*ref), "--s", color=c, lw=1.2, ms=7, mfc="white", mew=1.5)
        ax.set_title(f"{ph.capitalize()} TPMS", loc="left", fontweight="bold")
        ax.set_xlabel("relative density ρ")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("E* / E_s")
    axs[0].legend(frameon=False, fontsize=9, ncol=2)
    if md:
        axs[1].plot([], [], "--s", color="#52514e", mfc="white", label="MD (atomistic, 40 nm cells)")
        axs[1].plot([], [], "-o", color="#52514e", label="mesoscale (this model)")
        axs[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Mesoscale bonded-particle compression of 2×2×2 TPMS blocks (quasi-static, E* normalised by "
                 "the solid block)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "meso_moduli.png"), dpi=150)
    print(f"wrote {a.out}/meso_moduli.csv, meso_gibson_ashby.csv, meso_moduli.png")


if __name__ == "__main__":
    main()
