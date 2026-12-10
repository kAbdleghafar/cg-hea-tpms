"""High-resolution and large-strain check of the scaling result.
  R: res 20 to 5 %  (gyrN30, primN50; 4 materials), compared with the res-14 proof runs
  L: res 14 to 15 % (gyrN50, primN50, gyrN30; sigma_y/E_s 0.004 and 0.010), solids at res 10
Knockdown K(x) = lattice stress / own solid's stress at the same x = eps / eps_y.
    python3 examples/meso_proof_hires_analyze.py WORKDIR PROOF_WORKDIR   (after examples/meso_proof_hires.sh)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H, P = sys.argv[1], sys.argv[2]
RAMP = {"nu37_y004": "#6aabf1", "nu37_y010": "#0f4a96", "nu30_y010": "#6aabf1", "nu42_y010": "#0f4a96"}
LABEL = {"nu37_y004": "σ_y/E_s 0.004", "nu37_y010": "σ_y/E_s 0.010 (ν 0.37)", "nu30_y010": "ν 0.30",
         "nu42_y010": "ν 0.42"}
GNAME = {"gyrN50": "Gyroid network ρ 0.5", "primN50": "Primitive network ρ 0.5", "gyrN30": "Gyroid network ρ 0.3"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load(path):
    f = os.path.join(path, "stress_strain.txt")
    if not os.path.exists(f):
        return None
    d = np.loadtxt(f, comments="#", ndmin=2)
    if len(d) < 20:
        return None
    done = "Total wall" in open(os.path.join(path, "log.lammps")).read()
    return d[:, 1], d[:, 2], done


def solid_norm(path):
    e, s, _ = load(path)
    m = (e >= 1e-4) & (e <= 5e-4)
    E, b = np.polyfit(e[m], s[m], 1)
    over = np.where((e > 0.002) & (s < E * (e - 0.002) + b))[0]
    sy = float(s[over[0]])
    ey = sy / E
    return dict(E=E, sy=sy, ey=ey, x=e / ey, y=s / sy)


def knock(run, sol):
    r = load(run)
    if r is None:
        return None
    e, s, done = r
    x, y = e / sol["ey"], s / sol["sy"]
    m = (x >= 0.2) & (x <= sol["x"].max())
    k = y[m] / np.interp(x[m], sol["x"], sol["y"])
    E = np.polyfit(e[(e >= 1e-4) & (e <= 5e-4)], s[(e >= 1e-4) & (e <= 5e-4)], 1)[0] / sol["E"]
    at = lambda v: float(np.interp(v, x[m], k)) if x[m].max() >= v else np.nan
    return dict(x=x[m], k=k, E=E, at=at, done=done, emax=float(e.max()))


def spread(v):
    v = np.array([u for u in v if np.isfinite(u)])
    return 100 * np.ptp(v) / v.mean() if len(v) > 1 else np.nan


mats = ["nu37_y004", "nu37_y010", "nu30_y010", "nu42_y010"]
sol14 = {m: solid_norm(os.path.join(P, "runs", f"{m}__solid")) for m in mats}
# ---------- R: resolution ----------
print("R: res 20 vs res 14, to 5 % strain (K = lattice / own solid at the same eps/eps_y)")
print(f"{'geometry':8s} {'material':10s} {'done':5s} {'E* r14':>7s} {'E* r20':>7s} "
      + " ".join(f"{'K'+str(v)+' r14':>8s} {'r20':>6s}" for v in (1, 2, 4)))
R = {}
for g in ("gyrN30", "primN50"):
    for m in mats:
        a = knock(os.path.join(P, "runs", f"{m}__{g}"), sol14[m])
        b = knock(os.path.join(H, "runs", f"R_{m}__{g}"), sol14[m])
        R[g, m] = (a, b)
        if b is None:
            continue
        print(f"{g:8s} {m:10s} {str(b['done']):5s} {a['E']:7.4f} {b['E']:7.4f} "
              + " ".join(f"{a['at'](v):8.4f} {b['at'](v):6.4f}" for v in (1, 2, 4)))
print("\nspread (max-min)/mean at res 14 -> res 20")
for g in ("gyrN30", "primN50"):
    for test, ms in (("A yield", ["nu37_y004", "nu37_y010"]), ("B nu", ["nu30_y010", "nu37_y010", "nu42_y010"])):
        pairs = [R[g, m] for m in ms if R[g, m][1] is not None]
        if len(pairs) < 2:
            continue
        out = [f"E {spread([p[0]['E'] for p in pairs]):4.1f}->{spread([p[1]['E'] for p in pairs]):4.1f}%"]
        for v in (1, 2, 4):
            out.append(f"K{v} {spread([p[0]['at'](v) for p in pairs]):4.1f}->{spread([p[1]['at'](v) for p in pairs]):4.1f}%")
        print(f"  {g:8s} {test:8s} " + "  ".join(out))
print("\nres 20 / res 14 ratio of K (is the resolution shift the same for every material?)")
for g in ("gyrN30", "primN50"):
    for m in mats:
        a, b = R[g, m]
        if b is not None:
            print(f"  {g:8s} {m:10s} E {b['E'] / a['E']:.3f}  " +
                  "  ".join(f"K{v} {b['at'](v) / a['at'](v):.3f}" for v in (1, 2, 4)))

# ---------- L: large strain ----------
print("\nL: res 14 to 15 % strain, solids at res 10")
L, solL = {}, {}
for m in ("nu37_y004", "nu37_y010"):
    p = os.path.join(H, "runs", f"L_{m}__solid")
    if load(p) is not None:
        solL[m] = solid_norm(p)
        print(f"  solid {m}: sy {solL[m]['sy']:.5f} (res 14 proof {sol14[m]['sy']:.5f})  "
              f"strain reached {load(p)[0].max():.3f}")
xs = (1, 2, 4, 8, 16)
print(f"{'geometry':8s} {'material':10s} {'done':5s} {'eps':>6s} " + " ".join(f"{'K'+str(v):>7s}" for v in xs))
for g in ("gyrN50", "primN50", "gyrN30"):
    for m in ("nu37_y004", "nu37_y010"):
        if m not in solL:
            continue
        r = knock(os.path.join(H, "runs", f"L_{m}__{g}"), solL[m])
        L[g, m] = r
        if r is not None:
            print(f"{g:8s} {m:10s} {str(r['done']):5s} {r['emax']:6.3f} " + " ".join(f"{r['at'](v):7.4f}" for v in xs))
    if all((g, m) in L and L[g, m] is not None for m in ("nu37_y004", "nu37_y010")):
        print(f"  {g:8s} A spread " + " ".join(f"K{v} {spread([L[g, m]['at'](v) for m in ('nu37_y004', 'nu37_y010')]):4.1f}%" for v in xs))

# ---------- figure ----------
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(2, 4, figsize=(16, 7.6))
panels = [("gyrN30", ["nu37_y004", "nu37_y010"], "A: yield"), ("primN50", ["nu37_y004", "nu37_y010"], "A: yield"),
          ("gyrN30", ["nu30_y010", "nu42_y010"], "B: ν"), ("primN50", ["nu30_y010", "nu42_y010"], "B: ν")]
for ax, (g, ms, t) in zip(axs[0], panels):
    for m in ms:
        a, b = R[g, m]
        if a is not None:
            ax.plot(a["x"], a["k"], color=RAMP[m], lw=1.4, ls=(0, (4, 2)))
        if b is not None:
            ax.plot(b["x"], b["k"], color=RAMP[m], lw=2.2, label=LABEL[m])
    ax.set_xlim(0, 5)
    lo, hi = ax.get_ylim(); mid = 0.5 * (lo + hi); ax.set_ylim(mid * 0.7, mid * 1.3)
    ax.set_title(f"{GNAME[g]}\n{t}, res 20 (solid) vs res 14 (dashed)", fontsize=10, color=INK)
    ax.set_xlabel("strain / ε_y of the solid")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
axs[0, 0].set_ylabel("K = lattice / solid")
ax = axs[1, 0]
for m in ("nu37_y004", "nu37_y010"):
    if m in solL:
        ax.plot(solL[m]["x"], solL[m]["y"], color=RAMP[m], lw=2, label=LABEL[m])
ax.set_xlim(0, 17); ax.set_ylim(bottom=0)
ax.set_title("Solid to 15 % strain\n(stress / σ_y)", fontsize=10, color=INK)
ax.set_xlabel("strain / ε_y of the solid"); ax.legend(frameon=False, fontsize=9, loc="lower right")
for ax, g in zip(axs[1, 1:], ("gyrN50", "primN50", "gyrN30")):
    for m in ("nu37_y004", "nu37_y010"):
        r = L.get((g, m))
        if r is not None:
            ax.plot(r["x"], r["k"], color=RAMP[m], lw=2, label=LABEL[m])
    ax.set_xlim(0, 17)
    lo, hi = ax.get_ylim(); mid = 0.5 * (lo + hi); ax.set_ylim(mid * 0.6, mid * 1.4)
    ax.set_title(f"{GNAME[g]}\nto 15 % strain, res 14", fontsize=10, color=INK)
    ax.set_xlabel("strain / ε_y of the solid")
axs[1, 1].set_ylabel("K = lattice / solid")
for ax in axs.flat:
    ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.005, "Periodic single cells, rate 10⁻⁴ per τ, H/E_s 0.038. Top: same windows (±30 %) as the res-14 "
         "proof. Bottom: ±40 % windows. Overlapping colours = the parameter scales out.", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.5)
fig.savefig(os.path.join(H, "hires_check.png"), dpi=150)
print("wrote", os.path.join(H, "hires_check.png"))
