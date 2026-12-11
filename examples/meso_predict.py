#!/usr/bin/env python3
"""
meso_predict.py - predict a TPMS lattice's stress-strain curve for a new alloy without a new
simulation, from one reference pair of mesoscale runs (lattice + its solid) of any alloy.

    K(x) = sigma_lattice,ref / sigma_solid,ref   at the same x = strain / yield strain of the solid
    sigma_lattice,new(strain) = K(strain / eps_y,new) * sigma_alloy,new(strain)

The scaling test (examples/meso_proof.sh, docs/tutorial_scaling_database.md) found K the same
within about 5 % for solids whose yield differs 2.5x (same Poisson ratio), up to 15 % strain for
gyroid networks. It does NOT hold past a collapse of the cell. The hardening test
(examples/meso_proof_hardening.sh) found that the primitive network rho 0.5 collapses when the
alloy's hardening / yield is low (~4: peak at 9.6 % strain for sigma_y/E_s 0.010, 12.6 % for 0.004)
and keeps hardening when it is ~10, whatever the yield. Ti-Zr-Nb has H/sigma_y 3.7. K changes with
the Poisson ratio by up to ~10 %: use a reference run with the new alloy's Poisson ratio.

The new alloy is a solid mesoscale run (a folder with stress_strain.txt) or a measured bulk curve
(CSV or whitespace text: strain, stress in any stress unit; strain as a fraction, not %).

    python3 examples/meso_predict.py REF_LATTICE_RUN REF_SOLID_RUN --alloy NEW_SOLID_RUN_OR_CSV \\
        [--E 65.75 --yield 0.67] [--check NEW_LATTICE_RUN] [--out predicted.csv]
"""
import argparse, os, sys

import numpy as np


def curve(src):
    """(strain, stress) from a run folder (stress_strain.txt), a two-column CSV/text file, or a
    (strain, stress) pair of arrays."""
    if isinstance(src, tuple):
        return np.asarray(src[0], float), np.asarray(src[1], float)
    if os.path.isdir(src):
        d = np.loadtxt(os.path.join(src, "stress_strain.txt"), comments="#", ndmin=2)
        return d[:, 1], d[:, 2]
    txt = open(src).read().replace(",", " ").replace(";", " ").splitlines()
    rows = []
    for line in txt:
        try:
            v = [float(x) for x in line.split()[:2]]
        except ValueError:
            continue                                   # header or comment
        if len(v) == 2:
            rows.append(v)
    if len(rows) < 5:
        raise ValueError(f"{src}: need at least 5 rows of strain, stress")
    d = np.array(rows)
    d = d[np.argsort(d[:, 0], kind="stable")]
    return d[:, 0], d[:, 1]


def yield_point(e, s, E=None, sy=None, offset=0.002):
    """(0.2 %-offset yield stress, elastic slope). The slope is fitted between strains 1e-4 and
    5e-4 (simulations) or, if that window holds fewer than 3 points, below 30 % of the maximum
    stress (measured curves); E and sy override."""
    if E is None:
        m = (e >= 1e-4) & (e <= 5e-4)
        if m.sum() < 3:
            m = (e > 0) & (s > 0) & (s < 0.3 * s.max())
        if m.sum() < 2:
            raise ValueError("cannot fit the elastic slope: give --E")
        E, b = np.polyfit(e[m], s[m], 1)
    else:
        b = 0.0
    if sy is None:
        over = np.where((e > offset) & (s < E * (e - offset) + b))[0]
        if not len(over):
            raise ValueError("the curve does not reach the 0.2 % offset yield: give --yield")
        sy = float(s[over[0]])
    return float(sy), float(E)


def knockdown(lattice, solid):
    """K against x = strain / eps_y of the reference solid."""
    (el, sl), (es, ss) = curve(lattice), curve(solid)
    sy, E = yield_point(es, ss)
    x = el / (sy / E)
    keep = (x >= 0.2) & (el <= es.max())
    return x[keep], sl[keep] / np.interp(el[keep], es, ss)


def predict(K, e, s, E=None, sy=None):
    """Lattice stress at the strains e of the new alloy's curve s (nan outside K's range)."""
    sy, E = yield_point(e, s, E, sy)
    return s * np.interp(e / (sy / E), *K, left=np.nan, right=np.nan)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ref_lattice", help="reference lattice run folder")
    p.add_argument("ref_solid", help="reference solid run folder (same alloy, ν, rate)")
    p.add_argument("--alloy", required=True, help="new alloy: solid run folder, or CSV of strain, stress")
    p.add_argument("--E", type=float, help="new alloy's Young's modulus (stress units of --alloy)")
    p.add_argument("--yield", dest="sy", type=float, help="new alloy's 0.2 %% yield stress (stress units of --alloy)")
    p.add_argument("--check", help="lattice run of the new alloy, to compare with the prediction")
    p.add_argument("--out", help="write strain, predicted lattice stress (CSV)")
    a = p.parse_args(argv)
    K = knockdown(a.ref_lattice, a.ref_solid)
    e, s = curve(a.alloy)
    pred = predict(K, e, s, a.E, a.sy)
    ok = np.isfinite(pred)
    if not ok.any():
        sys.exit("the reference K does not cover the new alloy's strains")
    print(f"K covers strain / eps_y 0.2 to {K[0].max():.1f}: new-alloy strains up to {e[ok].max():.4f}")
    if a.out:
        np.savetxt(a.out, np.c_[e[ok], pred[ok]], delimiter=",", header="strain,lattice_stress", comments="")
        print("wrote", a.out)
    if a.check:
        et, st = curve(a.check)
        print(f"{'strain':>8s} {'predicted':>11s} {'simulated':>11s} {'error':>8s}")
        for eps in np.unique(np.r_[0.002, 0.005, np.linspace(0.01, 0.15, 15)]):
            if eps > min(e[ok].max(), et.max()):
                break
            pp, tt = np.interp(eps, e[ok], pred[ok]), np.interp(eps, et, st)
            print(f"{eps:8.3f} {pp:11.5g} {tt:11.5g} {100 * (pp / tt - 1):+7.1f}%")
    else:
        print(f"{'strain':>8s} {'lattice stress':>15s}")
        for eps in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15):
            if eps <= e[ok].max():
                print(f"{eps:8.3f} {np.interp(eps, e[ok], pred[ok]):15.5g}")


if __name__ == "__main__":
    main()
