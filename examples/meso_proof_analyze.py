"""Proof test analysis: does the lattice response collapse when normalised by the solid's
yield (sigma / sigma_y,solid against strain / eps_y, eps_y = sigma_y,solid / E_s)?
  A: sigma_y/E_s = 0.004 / 0.007 / 0.010 at nu 0.37   (does lattice yield scale with solid yield?)
  B: nu = 0.30 / 0.37 / 0.42 at sigma_y/E_s = 0.010   (how much does nu matter?)
Writes proof_results.csv, proof_collapse.png and prints a summary.
    python3 examples/meso_proof_analyze.py WORKDIR   (after examples/meso_proof.sh WORKDIR)
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
GEOS = [("solid", "Solid"), ("gyrN50", "Gyroid network ρ 0.5"), ("gyrS50", "Gyroid sheet ρ 0.5"),
        ("primN50", "Primitive network ρ 0.5"), ("gyrN30", "Gyroid network ρ 0.3")]
TEST_A = [("nu37_y004", "σ_y/E_s 0.004"), ("nu37_y007", "σ_y/E_s 0.007"), ("nu37_y010", "σ_y/E_s 0.010")]
TEST_B = [("nu30_y010", "ν 0.30"), ("nu37_y010", "ν 0.37"), ("nu42_y010", "ν 0.42")]
RAMP = ["#6aabf1", "#257de0", "#0f4a96"]                     # ordinal blue, light -> dark
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load(run):
    f = os.path.join(D, "runs", run, "stress_strain.txt")
    if not os.path.exists(f):
        return None
    d = np.loadtxt(f, comments="#", ndmin=2)
    if len(d) < 5:
        return None
    done = "Total wall" in open(os.path.join(D, "runs", run, "log.lammps")).read()
    return d[:, 1], d[:, 2], done


def modulus(e, s, lo=1e-4, hi=5e-4):
    m = (e >= lo) & (e <= hi)
    p = np.polyfit(e[m], s[m], 1)
    r2 = 1 - np.sum((s[m] - np.polyval(p, e[m])) ** 2) / np.sum((s[m] - s[m].mean()) ** 2)
    return p[0], p[1], r2


def offset_yield(e, s, E, b, off=0.002):
    over = np.where((e > off) & (s < E * (e - off) + b))[0]
    return float(s[over[0]]) if len(over) else np.nan


rows, curves = [], {}
mats = {m for m, _ in TEST_A + TEST_B}
for m in sorted(mats):
    meta = None
    for g, _ in GEOS:
        r = load(f"{m}__{g}")
        if r is None:
            continue
        e, s, done = r
        E, b, r2 = modulus(e, s)
        rows.append(dict(material=m, geometry=g, done=done, strain_max=float(e.max()), E=E, r2=r2,
                         yield_=offset_yield(e, s, E, b), s=s, e=e))
for m in mats:                                              # normalise by that material's solid
    sol = [r for r in rows if r["material"] == m and r["geometry"] == "solid"]
    for r in rows:
        if r["material"] == m:
            r["sy_solid"] = sol[0]["yield_"] if sol else np.nan
            r["Es_solid"] = sol[0]["E"] if sol else np.nan

with open(os.path.join(D, "proof_results.csv"), "w") as f:
    keys = ["material", "geometry", "done", "strain_max", "E_rel", "r2", "yield_rel", "s_at_2ey", "s_at_4ey",
            "kd_1", "kd_2", "kd_4"]
    f.write(",".join(keys) + "\n")
    for r in rows:
        ey = r["sy_solid"] / r["Es_solid"]
        x, y = r["e"] / ey, r["s"] / r["sy_solid"]
        r["x"], r["y"] = x, y
        r["E_rel"] = r["E"] / r["Es_solid"]
        r["yield_rel"] = r["yield_"] / r["sy_solid"]
        for k in (2, 4):
            r[f"s_at_{k}ey"] = float(np.interp(k, x, y)) if x.max() >= k else np.nan
    for r in rows:                                          # knockdown: lattice / own solid at the same eps/eps_y
        sol = [q for q in rows if q["material"] == r["material"] and q["geometry"] == "solid"]
        if sol and "x" in sol[0]:
            xs, ys = sol[0]["x"], sol[0]["y"]
            m = (r["x"] >= 0.2) & (r["x"] <= xs.max())
            r["kx"], r["kd"] = r["x"][m], r["y"][m] / np.interp(r["x"][m], xs, ys)
            for k in (1, 2, 4):
                r[f"kd_{k}"] = float(np.interp(k, r["kx"], r["kd"])) if len(r["kx"]) and r["kx"].max() >= k else np.nan
    for r in sorted(rows, key=lambda r: (r["geometry"], r["material"])):
        r.setdefault("kd_1", np.nan); r.setdefault("kd_2", np.nan); r.setdefault("kd_4", np.nan)
        f.write(",".join(str(round(r[k], 5)) if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")

print(f"{'geometry':10s} {'material':10s} {'done':5s} {'eps_max':>7s} {'E*/E_s':>7s} {'R2':>6s} "
      f"{'sy*/sy':>7s} {'kd(1)':>7s} {'kd(2)':>7s} {'kd(4)':>7s}")
for r in sorted(rows, key=lambda r: (r["geometry"], r["material"])):
    print(f"{r['geometry']:10s} {r['material']:10s} {str(r['done']):5s} {r['strain_max']:7.4f} {r['E_rel']:7.4f} "
          f"{r['r2']:6.3f} {r['yield_rel']:7.4f} {r['kd_1']:7.4f} {r['kd_2']:7.4f} {r['kd_4']:7.4f}")
print("\nspread (max-min)/mean across each test:")
for test, mats_ in (("A yield", TEST_A), ("B nu", TEST_B)):
    for g, _ in GEOS:
        sel = [r for r in rows if r["geometry"] == g and r["material"] in dict(mats_)]
        if len(sel) < 2:
            continue
        out = []
        for k in (("E_rel", "yield_rel", "kd_1", "kd_2", "kd_4") if g != "solid" else ("s_at_2ey", "s_at_4ey")):
            v = np.array([r[k] for r in sel], float)
            v = v[np.isfinite(v)]
            out.append(f"{k} {100 * np.ptp(v) / v.mean():5.1f}%" if len(v) > 1 else f"{k}   n/a")
        print(f"  {test:8s} {g:8s} n={len(sel)}  " + "  ".join(out))

# figure: column 0 = the solids themselves (stress / sigma_y against eps / eps_y);
# columns 1-4 = knockdown, lattice stress / its own solid's stress at the same eps / eps_y
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(2, len(GEOS), figsize=(16, 7.2), sharex=True)
for row, (test, label) in enumerate(((TEST_A, "A  Solid yield varied (ν 0.37)"), (TEST_B, "B  ν varied (σ_y/E_s 0.010)"))):
    for col, (g, gname) in enumerate(GEOS):
        ax = axs[row, col]
        for (m, mname), c in zip(test, RAMP):
            r = [r for r in rows if r["material"] == m and r["geometry"] == g]
            if not r:
                continue
            if g == "solid":
                ax.plot(r[0]["x"], r[0]["y"], color=c, lw=2, label=mname)
            elif "kd" in r[0]:
                ax.plot(r[0]["kx"], r[0]["kd"], color=c, lw=2, label=mname)
        ax.set_xlim(0, 5)
        if g == "solid":
            ax.set_ylim(0, 1.8)
        else:
            lo, hi = ax.get_ylim()
            mid = 0.5 * (lo + hi)
            ax.set_ylim(max(0, mid * 0.7), mid * 1.3)               # same ±30 % window in every panel
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        if row == 0:
            ax.set_title(gname + ("\n(stress / σ_y)" if g == "solid" else "\n(lattice / solid, ±30 % window)"),
                         fontsize=10.5, color=INK)
        if row == 1:
            ax.set_xlabel("strain / ε_y of the solid")
    axs[row, 0].legend(frameon=False, loc="lower right", fontsize=9)
fig.text(0.01, 0.005, "Periodic single cells, --res 14, rate 10⁻⁴ per τ, hardening H/E_s 0.038. Flat, overlapping "
         "lines in the lattice panels mean the lattice is a fixed fraction of its solid, whatever the parameter.",
         fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.96), h_pad=3.5)
for row, label in enumerate(("A  Solid yield varied (ν 0.37)", "B  ν varied (σ_y/E_s 0.010)")):
    y1 = axs[row, 0].get_position().y1
    fig.text(0.008, y1 + (0.062 if row == 0 else 0.022), label, fontsize=12, weight="bold", color=INK)
fig.savefig(os.path.join(D, "proof_collapse.png"), dpi=150)
print("wrote", os.path.join(D, "proof_collapse.png"))
