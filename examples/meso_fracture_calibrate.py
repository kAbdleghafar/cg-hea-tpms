#!/usr/bin/env python3
"""Failure strain of each calibration run (examples/meso_fracture_calibrate.sh).

    python3 examples/meso_fracture_calibrate.py WORKDIR [--target 0.10]

Failure strain = strain at which the stress first falls below half its peak. Prints break strain, peak
stress and strain, failure strain and broken-bond fraction, interpolates the break strain that gives
--target, and writes WORKDIR/fracture_calibration.png.
"""
import argparse, glob, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--target", type=float, default=0.10, help="failure strain to match (default 0.10)")
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(a.workdir, "runs", "*"))):
        f = os.path.join(d, "stress_strain.txt")
        if not os.path.exists(f):
            continue
        m = json.load(open(os.path.join(d, "meso.json")))
        t = np.loadtxt(f, comments="#", ndmin=2)
        e, s, nb = t[:, 1], t[:, 2], t[:, 4]
        i = int(np.argmax(s))
        low = np.where((np.arange(len(s)) > i) & (s < 0.5 * s[i]))[0]
        ef = float(e[low[0]]) if len(low) else np.nan
        done = "Total wall" in open(os.path.join(d, "log.lammps")).read()
        rows.append(dict(name=os.path.basename(d), eb=m["ecrit"], res=m["res"], mode="tension" if m.get("tension") else
                         "compression", peak=float(s[i]), e_peak=float(e[i]), e_fail=ef, broken=1 - nb[-1] / nb[0],
                         e_max=float(e.max()), done=done, e=e, s=s))
    print(f"{'run':28s} {'break':>6s} {'peak/E_s':>9s} {'at':>6s} {'fails at':>8s} {'broken':>7s} {'reached':>7s}")
    for r in rows:
        print(f"{r['name']:28s} {r['eb']:6.3f} {r['peak']:9.5f} {r['e_peak']:6.3f} "
              f"{('%.3f' % r['e_fail']) if np.isfinite(r['e_fail']) else '  none':>8s} {r['broken']:7.1%} "
              f"{r['e_max']:7.3f}{'' if r['done'] else ' (running)'}")
    for (mode, res) in sorted({(r["mode"], r["res"]) for r in rows}):
        sel = sorted([r for r in rows if r["mode"] == mode and r["res"] == res and np.isfinite(r["e_fail"])],
                     key=lambda r: r["eb"])
        if len(sel) >= 2:
            eb = np.interp(a.target, [r["e_fail"] for r in sel], [r["eb"] for r in sel], left=np.nan, right=np.nan)
            print(f"{mode}, res {res}: failure at {a.target:g} needs break strain {eb:.4f}"
                  + ("" if np.isfinite(eb) else " (outside the sweep)"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for r in rows:
        ax.plot(100 * r["e"], r["s"] * 110, lw=1.8, ls="-" if r["mode"] == "tension" else "--",
                label=f"{r['mode']}, res {r['res']}, break {r['eb']:g}")
    ax.axvline(100 * a.target, color="#bdbdbd", lw=1)
    ax.set(xlabel="strain (%)", ylabel="stress (GPa, E_s = 110 GPa)", title="Periodic solid with bond breaking")
    ax.grid(color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.workdir, "fracture_calibration.png"), dpi=130)


if __name__ == "__main__":
    main()
