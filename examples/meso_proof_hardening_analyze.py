"""Hardening test on the primitive network rho 0.5 (res 14, periodic, to 15 %): is the collapse set by the
solid's yield or by its hardening relative to yield?
    python3 examples/meso_proof_hardening_analyze.py HARD_WORKDIR HIRES_WORKDIR
HARD_WORKDIR from examples/meso_proof_hardening.sh, HIRES_WORKDIR from examples/meso_proof_hires.sh (L runs).
Writes HARD_WORKDIR/hardening_test.png and prints the table.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HD, HI = sys.argv[1], sys.argv[2]
CASES = [  # label, lattice run, solid run, colour, dash
    ("σ_y/E_s 0.004, H/E_s 0.038", f"{HI}/runs/L_nu37_y004__primN50", f"{HI}/runs/L_nu37_y004__solid", "#6aabf1", "-"),
    ("σ_y/E_s 0.004, H/E_s 0.015", f"{HD}/runs/y004_H015__primN50", f"{HD}/runs/y004_H015__solid", "#6aabf1", "--"),
    ("σ_y/E_s 0.010, H/E_s 0.095", f"{HD}/runs/y010_H095__primN50", f"{HD}/runs/y010_H095__solid", "#0f4a96", "--"),
    ("σ_y/E_s 0.010, H/E_s 0.038", f"{HI}/runs/L_nu37_y010__primN50", f"{HI}/runs/L_nu37_y010__solid", "#0f4a96", "-"),
]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load(p):
    f = os.path.join(p, "stress_strain.txt")
    if not os.path.exists(f):
        return None
    d = np.loadtxt(f, comments="#", ndmin=2)
    return (d[:, 1], d[:, 2], "Total wall" in open(os.path.join(p, "log.lammps")).read()) if len(d) > 20 else None


def solid(p):
    e, s, done = load(p)
    m = (e >= 1e-4) & (e <= 5e-4)
    E, b = np.polyfit(e[m], s[m], 1)
    sy = float(s[np.where((e > 0.002) & (s < E * (e - 0.002) + b))[0][0]])
    m = (e >= 0.05) & (e <= 0.15)                 # late hardening slope of the solid itself
    Ht = np.polyfit(e[m], s[m], 1)[0] if m.sum() > 10 else np.nan
    return dict(E=E, sy=sy, ey=sy / E, Ht=Ht, e=e, s=s, done=done)


rows = []
print(f"{'case':30s} {'done':5s} {'eps':>6s} {'sy/E':>7s} {'Ht/E':>7s} {'Ht/sy':>6s} {'peak eps':>8s} "
      f"{'peak x':>7s} {'s15/peak':>8s} {'K4':>6s} {'K8':>6s}")
for lab, lp, sp, c, ls in CASES:
    if load(lp) is None or load(sp) is None:
        print(f"{lab:30s} not started"); continue
    so = solid(sp)
    e, s, done = load(lp)
    i = int(np.argmax(s))
    drop = s[-1] / s[i]
    collapsed = drop < 0.95 and e[i] < e.max() - 0.005
    x = e / so["ey"]
    m = (x >= 0.2) & (e <= so["e"].max())
    k = s[m] / np.interp(e[m], so["e"], so["s"])
    at = lambda v: float(np.interp(v, x[m], k)) if x[m].max() >= v else np.nan
    rows.append(dict(lab=lab, c=c, ls=ls, e=e, s=s, so=so, x=x[m], k=k, peak=e[i], collapsed=collapsed))
    print(f"{lab:30s} {str(done):5s} {e.max():6.3f} {so['sy']/so['E']:7.4f} {so['Ht']/so['E']:7.4f} "
          f"{so['Ht']/so['sy']:6.2f} {(e[i] if collapsed else np.nan):8.4f} {(e[i]/so['ey'] if collapsed else np.nan):7.2f} "
          f"{drop:8.3f} {at(4):6.4f} {at(8):6.4f}")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
for r in rows:
    axs[0].plot(r["so"]["e"] * 100, r["so"]["s"] / r["so"]["sy"], color=r["c"], ls=r["ls"], lw=2, label=r["lab"])
    axs[1].plot(r["e"] * 100, r["s"] / r["so"]["sy"], color=r["c"], ls=r["ls"], lw=2, label=r["lab"])
    axs[2].plot(r["x"] * r["so"]["ey"] * 100, r["k"], color=r["c"], ls=r["ls"], lw=2, label=r["lab"])
axs[0].set(title="Solids", xlabel="strain (%)", ylabel="stress / σ_y of the solid")
axs[1].set(title="Primitive network ρ 0.5", xlabel="strain (%)", ylabel="stress / σ_y of the solid")
axs[2].set(title="Knockdown K = lattice / solid", xlabel="strain (%)", ylabel="K at the same strain / ε_y")
for ax in axs:
    ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False); ax.set_ylim(bottom=0)
axs[1].legend(frameon=False, fontsize=8.5, loc="lower right")
fig.text(0.01, 0.01, "Periodic single cell, --res 14, ν 0.37, rate 10⁻⁴ per τ; solids at res 10. Light = weak alloy, "
         "dark = strong; dashed = hardening swapped to the other alloy's H/σ_y.", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(HD, "hardening_test.png"), dpi=150)
print("wrote", os.path.join(HD, "hardening_test.png"))
