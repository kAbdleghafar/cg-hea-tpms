#!/usr/bin/env python3
"""Follow-up checks of the Ti-6Al-4V validation (run_checks.sh): why do the tests peak and collapse while the
periodic single cells keep hardening?

    python3 examples/validation/ti64_tpms/checks.py WORKDIR [--bulk-yield 1000]

(a) Hardening: G30 run with bulk hardening 1 GPa (H1_G30) against the knockdown prediction, K of the 3 GPa
    run x the bulk curve with 1 GPa (as hardening_sensitivity.py does). Agreement means one run per lattice
    serves any hardening.
(b) Block size: 2x2x2 periodic blocks (B2_*) against single cells at the same resolution (R_*). A band of
    cells can buckle or shear in a block, not in one periodic cell.
(c) Fracture: the six lattices with bond breaking (F_*, break strain from meso_fracture_calibrate.sh)
    against the tests and the runs without breaking.
(e) The same with bulk hardening 1 GPa (F1_*), and (g) finite 3x3x3 blocks with free sides (FB_*) against
    periodic cells with the same settings (F1R_*): checks_h1.png.
(h) Tension-only breaking (--break-tension-only, patched LAMMPS): gyroid cells T1_* and the finite block
    TB_G30 with its periodic reference T1R_G30, against the tests and the runs where compressed bonds break
    too (F1_*, FB_G30, F1R_G30): checks_tension_only.png. (j) G45 tension only: the periodic cell at res 14
    and 10 (T1_G45, T1R_G45) against a 2x2x2 periodic block (T2_G45).
(k) Break strain: G30 and G45 cells at res 10, tension only, break strain 0.125 / 0.15 / 0.20 (T1R_, E15R_,
    E20R_); (l) the primitives P30 and P45 with tension-only breaking (T1_) against F1_: checks_break_strain.png.
(m) Geometry and friction, gyroid cells at res 10, tension only: walls at the measured printed thickness (W_)
    and Coulomb friction 0.5 between broken pieces (FR_) against T1R_; (n) P30 at res 14 with friction (FR_P30)
    against T1_P30 and F1_P30: checks_geometry_friction.png.
(o) Cell-to-cell density scatter: 2x2x2 periodic blocks at res 10, tension only (SC9_, SC9S2_, SC18_G45;
    SC10_G30) against the uniform block T2_G45 and the cells T1R_: checks_scatter.png.
(q) Finite 5x5x5 G45 cubes (the 10 mm test cube) at res 10, tension only, free sides, bonded grips, uniform
    and with density scatter 0.09 (F5_, F5SC9_G45), against the periodic cell and blocks: checks_finite.png.
(r) Random packing (meso_tpms.py --packing rcp, break strain 0.104): G45 cells with three seeds (RP_, RPS1_, RPS2_),
    a 2x2x2 block (RP2_), constant-thickness walls cut from FCC and random packings (FW_, RPW_) and the packing
    that follows the wall (--packing shell: SH_, SHS1_, SHS2_); blind on G30, P30, P45 (RP_): checks_packing.png.
Stresses in MPa: every run x (bulk yield / 0.2 % yield of the solid run). Measured curves are corrected for
the machine compliance as in compare.py. Missing runs are skipped. Writes WORKDIR/checks.png, checks.csv, and
the corrected test curves to WORKDIR/test_corrected/A_*.csv (for examples/meso_render_ovito.py --reference).
"""
import argparse, csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from meso_predict import curve, yield_point, knockdown, predict  # noqa: E402
import compare  # noqa: E402

PTS = (0.02, 0.04, 0.06, 0.10)


def at(e, s, q):
    return float(np.interp(q, e, s)) if len(e) and e.max() >= q else np.nan


def drops(e, s):
    """Peak stress, strain at the peak, and strains where the stress first falls below 90 % and 70 % of it."""
    ip = compare.first_peak(e, s)[0]
    out = [s[ip], e[ip]]
    for f in (0.9, 0.7):
        k = np.where(s[ip:] < f * s[ip])[0]
        out.append(e[ip + k[0]] if len(k) else np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("workdir")
    ap.add_argument("--bulk-yield", type=float, default=1000.0)
    ap.add_argument("--bulk-E", type=float, default=110000.0)
    ap.add_argument("--dense", type=float, default=0.35)
    a = ap.parse_args()
    runs = os.path.join(a.workdir, "runs")
    have = lambda lab: compare.run_file(os.path.join(runs, lab)) is not None
    es, ss = compare.run_curve(os.path.join(runs, "solid"))
    sy_red, E_red = yield_point(es, ss)
    sc = a.bulk_yield / sy_red
    sol, E = ss * sc, E_red * sc
    H_run = json.load(open(os.path.join(runs, "solid", "meso.json")))["hardening"] * a.bulk_E
    geo = {r["surface"][0].upper() + str(round(float(r["design_density"]) * 100)): float(r["printed_density"])
           for r in csv.DictReader(open(os.path.join(HERE, "geometry_A.csv")))}

    tests, inv = {}, []                                   # measured curves; compliance as in compare.py
    for lab, surf in compare.CASES:
        em, sm = curve(os.path.join(HERE, f"A_{lab}.csv"))
        exp = compare.describe(em, sm, True)
        tests[lab] = (em, sm, exp)
        if have(lab) and geo[lab] >= a.dense:
            el, sl = compare.run_curve(os.path.join(runs, lab))
            m = (el >= 1e-4) & (el <= 5e-4)
            inv.append(1 / exp["E"] - 1 / (np.polyfit(el[m], sl[m], 1)[0] / E_red * a.bulk_E))
    C = float(np.mean(inv))
    test = {k: (em - exp["e0"] - C * sm, sm, exp) for k, (em, sm, exp) in tests.items()}
    tdir = os.path.join(a.workdir, "test_corrected")      # for meso_render_ovito.py --reference
    os.makedirs(tdir, exist_ok=True)
    for k, (et, st, _) in test.items():
        keep = np.r_[True, np.diff(np.floor(et / 2e-4)) != 0]   # about one point per 0.02 % strain
        np.savetxt(os.path.join(tdir, f"A_{k}.csv"), np.column_stack([et[keep], st[keep]]), delimiter=",",
                   fmt=["%.6f", "%.3f"], header="strain,stress_MPa", comments="")

    def run(lab):
        el, sl = compare.run_curve(os.path.join(runs, lab))
        d = np.loadtxt(compare.run_file(os.path.join(runs, lab)), comments="#", ndmin=2)
        return el, sl * sc, d[:, 4] / d[0, 4]                         # strain, MPa, bond fraction

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    rows = []
    fmt = lambda v: f"{v:7.2f}" if np.isfinite(v) else f"{'-':>7s}"
    hdr = " ".join(f"{'@' + str(round(100 * q)) + '%':>7s}" for q in PTS)
    print(f"machine compliance {1000 * C:.4f} /GPa; solid scale {sc:.4g} MPa per E_s")

    # (a) hardening
    ax = axs[0, 0]
    ec, sm, _ = test["G30"]
    ax.plot(100 * ec, sm, color="#4a8fdc", lw=2.2, label="test G30")
    if have("G30") and have("H1_G30"):
        e3, s3, _ = run("G30")
        e1, s1, _ = run("H1_G30")
        h1 = json.load(open(os.path.join(runs, "H1_G30", "meso.json")))["hardening"] * a.bulk_E
        K = knockdown((e3, s3 / sc), (es, ss))
        sb = sol - (H_run - h1) * np.clip(es - sol / E, 0, None)
        ok = es <= e3.max()
        p = predict(K, es[ok], sb[ok], E, a.bulk_yield)
        ax.plot(100 * e3, s3, color="#0f4a96", lw=1.5, ls="--", label=f"run, H {H_run / 1000:g} GPa")
        ax.plot(100 * e1, s1, color="#c2410c", lw=1.5, ls="--", label=f"run, H {h1 / 1000:g} GPa")
        ax.plot(100 * es[ok], p, color="#c2410c", lw=1.2, ls=":", label=f"K x bulk curve with H {h1 / 1000:g} GPa")
        r = [at(e1, s1, q) / at(es[ok], p, q) for q in PTS]
        print(f"\n(a) hardening: run H {h1 / 1000:g} GPa / knockdown prediction  {hdr}\n{'':47s}"
              + " ".join(fmt(v) for v in r))
        r2 = [at(e1, s1, q) / at(e3, s3, q) for q in PTS]
        print(f"{'run H 1 / run H 3':47s}" + " ".join(fmt(v) for v in r2))
        rows.append(dict(check="hardening", case="H1_G30/prediction", **{f"r{round(100 * q)}": v for q, v in zip(PTS, r)}))
        rows.append(dict(check="hardening", case="H1_G30/G30", **{f"r{round(100 * q)}": v for q, v in zip(PTS, r2)}))
    ax.set_title("(a) Bulk hardening, sheet gyroid ρ 0.43")

    # (b) block size
    ax = axs[0, 1]
    print(f"\n(b) 2x2x2 block / single cell, same resolution  {hdr}   block peak?")
    for lab, col in (("G30", "#4a8fdc"), ("P30", "#c2410c")):
        ec, sm, _ = test[lab]
        ax.plot(100 * ec, sm, color=col, lw=2.2, alpha=0.45, label=f"test {lab}")
        if have("R_" + lab) and have("B2_" + lab):
            er, sr, _ = run("R_" + lab)
            eb, sb2, _ = run("B2_" + lab)
            ax.plot(100 * er, sr, color=col, lw=1.4, ls=":", label=f"1 cell {lab}")
            ax.plot(100 * eb, sb2, color=col, lw=1.6, ls="--", label=f"2x2x2 block {lab}")
            r = [at(eb, sb2, q) / at(er, sr, q) for q in PTS]
            d = compare.describe(eb, sb2, False)
            print(f"{lab:47s}" + " ".join(fmt(v) for v in r)
                  + (f"   yes, {100 * d['ein_peak']:.1f} % inelastic" if d["peaked"] else "   no"))
            rows.append(dict(check="block", case=lab, **{f"r{round(100 * q)}": v for q, v in zip(PTS, r)},
                             peaked=d["peaked"]))
    ax.set_title("(b) Periodic block vs single cell")

    # (c) fracture
    cols = {"15": "#9cc3f0", "30": "#4a8fdc", "45": "#0f4a96"}

    def fracture(prefix, pair, what):
        print(f"\n{what}: peak (MPa) and strain at peak / collapse, test vs model with bond breaking")
        print(f"{'case':5s} {'peak test':>9s} {'F':>6s} {'no-F':>6s} | {'e_peak test':>11s} {'F':>6s} | "
              f"{'collapse test':>13s} {'F':>6s} | {'bonds left':>10s}")
        for lab, surf in compare.CASES:
            ax = pair[0 if surf == "gyroid" else 1]
            ec, sm, exp = test[lab]
            c = cols[lab[1:]]
            ax.plot(100 * ec, sm, color=c, lw=2.2, label=f"test {lab}")
            if have(lab):
                e0, s0, _ = run(lab)
                ax.plot(100 * e0, s0, color=c, lw=1.0, ls=":", label=None)
            if not have(prefix + lab):
                continue
            ef, sf, bf = run(prefix + lab)
            if ef.max() < 0.01:
                print(f"{lab:5s} running (at {100 * ef.max():.1f} %)")
                continue
            ax.plot(100 * ef, sf, color=c, lw=1.6, ls="--", label=f"model {lab}, bonds break")
            ipk = compare.first_peak(ec, sm)[0]
            coll = np.where(sm[ipk:] < 0.9 * sm[ipk])[0]
            e_coll = ec[ipk + coll[0]] if len(coll) else np.nan
            fp, fc = compare.first_peak(ef, sf)
            nf = float(np.nanmax(s0)) if have(lab) else np.nan
            log = os.path.join(runs, prefix + lab, "log.lammps")
            done = os.path.exists(log) and "Total wall" in open(log).read()
            print(f"{lab:5s} {sm[ipk]:9.0f} {sf[fp]:6.0f} {nf:6.0f} | {100 * ec[ipk]:10.1f}% {100 * ef[fp]:5.1f}% | "
                  f"{100 * e_coll:12.1f}% {(100 * ef[fc] if fc is not None else np.nan):5.1f}% | {100 * bf[-1]:9.1f}%"
                  + ("" if done else f"  (run at {100 * ef.max():.1f} %)"))
            rows.append(dict(check="fracture" + prefix.rstrip("_"), case=lab, test_peak=sm[ipk], F_peak=sf[fp],
                             noF_max=nf, test_e_peak=ec[ipk], F_e_peak=ef[fp], test_e_collapse=e_coll,
                             F_e_collapse=ef[fc] if fc is not None else np.nan, bonds_left=bf[-1]))

    fracture("F_", axs[1], f"(c) fracture, bulk hardening {H_run / 1000:g} GPa")
    axs[1, 0].set_title("(c) Bond breaking, sheet gyroid (dotted: no breaking)")
    axs[1, 1].set_title("(d) Bond breaking, sheet primitive (dotted: no breaking)")
    for ax in axs.flat:
        ax.set(xlabel="specimen strain (%), test corrected for machine compliance", ylabel="stress (MPa)",
               xlim=(0, 15))
        ax.set_ylim(bottom=0); ax.grid(color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, f"Runs scaled to a bulk yield of {a.bulk_yield:g} MPa (E {a.bulk_E / 1000:g} GPa). "
             f"Machine compliance {1000 * C:.3f} /GPa. Test: doi:10.17632/hmvg6rhfxj.2.", fontsize=8.5,
             color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(a.workdir, "checks.png"), dpi=130)
    style = lambda ax: (ax.set(xlabel="specimen strain (%), test corrected for machine compliance",
                               ylabel="stress (MPa)", xlim=(0, 15)), ax.set_ylim(bottom=0),
                        ax.grid(color="#e6e6e6"), ax.spines[["top", "right"]].set_visible(False),
                        ax.legend(frameon=False, fontsize=8, loc="lower right"))
    if any(have(p + lab) for p in ("F1_", "FB_") for lab, _ in compare.CASES):
        fig2, ax2 = plt.subplots(1, 3, figsize=(18, 5.2))
        fracture("F1_", ax2[:2], "(e) fracture, bulk hardening 1 GPa (G15 not run)")
        ax2[0].set_title("(e) Bond breaking, hardening 1 GPa, sheet gyroid (dotted: no breaking, 3 GPa)")
        ax2[1].set_title("(f) Bond breaking, hardening 1 GPa, sheet primitive")
        print(f"\n(g) finite 3x3x3 block / periodic cell, hardening 1 GPa, bonds break  {hdr}   peak / collapse")
        ax = ax2[2]
        for lab, col in (("G30", "#4a8fdc"), ("P30", "#c2410c")):
            ec, sm, _ = test[lab]
            ax.plot(100 * ec, sm, color=col, lw=2.2, alpha=0.45, label=f"test {lab}")
            if not (have("F1R_" + lab) and have("FB_" + lab)):
                continue
            er, sr, _ = run("F1R_" + lab)
            eb, sb2, bb = run("FB_" + lab)
            ax.plot(100 * er, sr, color=col, lw=1.4, ls=":", label=f"periodic cell {lab}")
            ax.plot(100 * eb, sb2, color=col, lw=1.6, ls="--", label=f"finite block {lab}")
            r = [at(eb, sb2, q) / at(er, sr, q) for q in PTS]
            fp, fc = compare.first_peak(eb, sb2)
            print(f"{lab:47s}" + " ".join(fmt(v) for v in r) + f"   {100 * eb[fp]:.1f} % / "
                  + (f"{100 * eb[fc]:.1f} %" if fc is not None else "-") + f"  (block at {100 * eb.max():.1f} %)")
            rows.append(dict(check="finite", case=lab, **{f"r{round(100 * q)}": v for q, v in zip(PTS, r)},
                             F_peak=sb2[fp], F_e_peak=eb[fp], F_e_collapse=eb[fc] if fc is not None else np.nan,
                             bonds_left=bb[-1]))
        print(f"\n(g) peak (MPa) and strain at peak / below 90 % / below 70 % of the peak: test, finite block, "
              "periodic cell")

        print(f"{'case':5s} {'':6s} {'peak':>6s} {'e_peak':>7s} {'90 %':>6s} {'70 %':>6s}")
        for lab in ("G30", "P30"):
            if not (have("F1R_" + lab) and have("FB_" + lab)):
                continue
            for name, (e, s) in (("test", test[lab][:2]), ("block", run("FB_" + lab)[:2]),
                                 ("cell", run("F1R_" + lab)[:2])):
                pk, ep, e90, e70 = drops(e, s)
                print(f"{lab:5s} {name:6s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}%")
                rows.append(dict(check="finite_vs_test", case=f"{lab} {name}", peak=pk, e_peak=ep,
                                 e_90=e90, e_70=e70))
        ax.set_title("(g) Finite 3×3×3 block vs periodic cell (res 10, 1 GPa, bonds break)")
        for x in ax2:
            style(x)
        ax2[2].legend(frameon=False, fontsize=8, loc="lower center")
        fig2.text(0.01, 0.01, f"Runs scaled to a bulk yield of {a.bulk_yield:g} MPa. Finite blocks: free sides, "
                  "bonded grips; strain from the grip displacement, stress = force / block footprint.",
                  fontsize=8.5, color="#6b6b6b")
        fig2.tight_layout(rect=(0, 0.04, 1, 1))
        fig2.savefig(os.path.join(a.workdir, "checks_h1.png"), dpi=130)
        print("wrote", os.path.join(a.workdir, "checks_h1.png"))
    if any(have(p + "G30") for p in ("T1_", "TB_")):
        print("\n(h) tension-only breaking: peak (MPa) and strain at peak / below 90 % / below 70 % of the peak")
        print(f"{'case':5s} {'':26s} {'peak':>6s} {'e_peak':>7s} {'90 %':>6s} {'70 %':>6s} {'bonds left':>10s}")
        g45 = any(have(p + "G45") for p in ("T1R_", "T2_"))
        fig3, ax3 = plt.subplots(1, 3 if g45 else 2, figsize=(19.5 if g45 else 13, 5.2))
        sets = (("G30", "G45"), ax3[0], (("F1_", "compressed bonds break", "--"), ("T1_", "tension only", "-"))), \
               (("G30",), ax3[1], (("F1R_", "periodic, both", ":"), ("T1R_", "periodic, tension only", "-."),
                                   ("FB_", "finite block, both", "--"), ("TB_", "finite block, tension only", "-")))
        if g45:
            sets += ((("G45",), ax3[2], (("T1_", "cell, res 14", "--"), ("T1R_", "cell, res 10", "-."),
                                         ("T2_", "2×2×2 periodic block, res 10", "-"))),)
        for labs, ax, variants in sets:
            for lab in labs:
                c = cols[lab[1:]]
                e, s_ = test[lab][:2]
                ax.plot(100 * e, s_, color=c, lw=2.4, alpha=0.4, label=f"test {lab}")
                pk, ep, e90, e70 = drops(e, s_)
                print(f"{lab:5s} {'test':26s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}%")
                for pre, name, ls in variants:
                    if not have(pre + lab):
                        continue
                    e, s_, bf = run(pre + lab)
                    if e.max() < 0.01:
                        continue
                    ax.plot(100 * e, s_, color=c, lw=1.5, ls=ls, label=f"{lab} {name}")
                    pk, ep, e90, e70 = drops(e, s_)
                    print(f"{lab:5s} {name:26s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}% "
                          f"{100 * bf[-1]:9.1f}%" + ("" if e.max() > 0.149 else f"  (run at {100 * e.max():.1f} %)"))
                    rows.append(dict(check="tension_only", case=f"{pre}{lab}", peak=pk, e_peak=ep, e_90=e90,
                                     e_70=e70, bonds_left=bf[-1]))
        ax3[0].set_title("(h) Gyroid cells, hardening 1 GPa: compressed bonds break too vs tension only")
        ax3[1].set_title("(i) G30: finite 3×3×3 block and periodic cell (res 10)")
        if g45:
            ax3[2].set_title("(j) G45, tension only: periodic cell vs 2×2×2 periodic block")
        for x in ax3:
            style(x)
        ax3[0].set_ylim(0, 620)
        ax3[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
        fig3.text(0.01, 0.01, f"Runs scaled to a bulk yield of {a.bulk_yield:g} MPa. Tension only: "
                  "--break-tension-only (bond keyword break/compression no, patched LAMMPS).",
                  fontsize=8.5, color="#6b6b6b")
        fig3.tight_layout(rect=(0, 0.04, 1, 1))
        fig3.savefig(os.path.join(a.workdir, "checks_tension_only.png"), dpi=130)
        print("wrote", os.path.join(a.workdir, "checks_tension_only.png"))
    if any(have(p + lab) for p in ("E15R_", "E20R_", "T1_") for lab in ("G30", "G45", "P30", "P45")):
        print("\n(k) break strain, tension only, res 10 cells; (l) primitives, both ways vs tension only (res 14)")
        print(f"{'case':5s} {'':26s} {'peak':>6s} {'e_peak':>7s} {'90 %':>6s} {'70 %':>6s} {'bonds left':>10s}")
        fig4, ax4 = plt.subplots(1, 2, figsize=(13, 5.2))
        sets = ((("G30", "G45"), ax4[0], (("T1R_", "break strain 0.125", "-."), ("E15R_", "break strain 0.15", "--"),
                                          ("E20R_", "break strain 0.20", "-"))),
                (("P30", "P45"), ax4[1], (("F1_", "compressed bonds break", "--"), ("T1_", "tension only", "-"))))
        for labs, ax, variants in sets:
            for lab in labs:
                c = cols[lab[1:]]
                e, s_ = test[lab][:2]
                ax.plot(100 * e, s_, color=c, lw=2.4, alpha=0.4, label=f"test {lab}")
                pk, ep, e90, e70 = drops(e, s_)
                print(f"{lab:5s} {'test':26s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}%")
                for pre, name, ls in variants:
                    if not have(pre + lab):
                        continue
                    e, s_, bf = run(pre + lab)
                    if e.max() < 0.01:
                        continue
                    ax.plot(100 * e, s_, color=c, lw=1.5, ls=ls, label=f"{lab} {name}")
                    pk, ep, e90, e70 = drops(e, s_)
                    print(f"{lab:5s} {name:26s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}% "
                          f"{100 * bf[-1]:9.1f}%" + ("" if e.max() > 0.149 else f"  (run at {100 * e.max():.1f} %)"))
                    rows.append(dict(check="break_strain", case=f"{pre}{lab}", peak=pk, e_peak=ep, e_90=e90,
                                     e_70=e70, bonds_left=bf[-1]))
        ax4[0].set_title("(k) Gyroid cells, tension only, res 10: break strain")
        ax4[1].set_title("(l) Primitive cells, res 14: compressed bonds break too vs tension only")
        for x in ax4:
            style(x)
        ax4[0].set_ylim(0, 620)
        ax4[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
        ax4[1].set_ylim(0, 620)
        ax4[1].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
        fig4.text(0.01, 0.01, f"Runs scaled to a bulk yield of {a.bulk_yield:g} MPa, bulk hardening 1 GPa. "
                  "Break strain 0.125: calibrated to the 10 % elongation of LPBF Ti-6Al-4V in uniform tension.",
                  fontsize=8.5, color="#6b6b6b")
        fig4.tight_layout(rect=(0, 0.04, 1, 1))
        fig4.savefig(os.path.join(a.workdir, "checks_break_strain.png"), dpi=130)
        print("wrote", os.path.join(a.workdir, "checks_break_strain.png"))
    if any(have(p + lab) for p in ("W_", "FR_") for lab in ("G30", "G45", "P30")):
        print("\n(m) gyroid cells res 10, tension only: printed wall thickness, friction; (n) P30 res 14, friction")
        print(f"{'case':5s} {'':30s} {'peak':>6s} {'e_peak':>7s} {'90 %':>6s} {'70 %':>6s} {'bonds left':>10s}"
              f" {'at 14-15 %':>10s}")
        fig5, ax5 = plt.subplots(1, 2, figsize=(13, 5.2))
        tail_mean = lambda e, s_: float(s_[(e >= 0.14) & (e <= 0.15)].mean()) if (e >= 0.14).any() else float("nan")
        sets = ((("G30", "G45"), ax5[0], (("T1R_", "weighed density, frictionless", "-."),
                                          ("W_", "measured wall thickness", "--"), ("FR_", "friction 0.5", "-"))),
                (("P30",), ax5[1], (("F1_", "compressed bonds break", ":"), ("T1_", "tension only", "-."),
                                    ("FR_", "tension only, friction 0.5", "-"))))
        for labs, ax, variants in sets:
            for lab in labs:
                c = cols[lab[1:]]
                e, s_ = test[lab][:2]
                ax.plot(100 * e, s_, color=c, lw=2.4, alpha=0.4, label=f"test {lab}")
                pk, ep, e90, e70 = drops(e, s_)
                late = tail_mean(e, s_)
                print(f"{lab:5s} {'test':30s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}%"
                      f" {'':10s} {late:10.0f}")
                for pre, name, ls in variants:
                    if not have(pre + lab):
                        continue
                    e, s_, bf = run(pre + lab)
                    if e.max() < 0.01:
                        continue
                    ax.plot(100 * e, s_, color=c, lw=1.5, ls=ls, label=f"{lab} {name}")
                    pk, ep, e90, e70 = drops(e, s_)
                    late = tail_mean(e, s_)
                    print(f"{lab:5s} {name:30s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}% "
                          f"{100 * bf[-1]:9.1f}% {late:10.0f}"
                          + ("" if e.max() > 0.149 else f"  (run at {100 * e.max():.1f} %)"))
                    rows.append(dict(check="geometry_friction", case=f"{pre}{lab}", peak=pk, e_peak=ep, e_90=e90,
                                     e_70=e70, bonds_left=bf[-1], stress_14_15=late))
        ax5[0].set_title("(m) Gyroid cells, tension only, res 10: wall thickness and friction")
        ax5[1].set_title("(n) P30 cell, res 14: friction between broken pieces")
        for x in ax5:
            style(x)
            x.set_ylim(0, 620)
            x.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
        fig5.text(0.01, 0.01, f"Runs scaled to a bulk yield of {a.bulk_yield:g} MPa, bulk hardening 1 GPa, break "
                  "strain 0.125. Measured wall: G30 0.234 mm, G45 0.351 mm (densities 0.328, 0.475 instead of "
                  "the weighed 0.426, 0.589).", fontsize=8.5, color="#6b6b6b")
        fig5.tight_layout(rect=(0, 0.04, 1, 1))
        fig5.savefig(os.path.join(a.workdir, "checks_geometry_friction.png"), dpi=130)
        print("wrote", os.path.join(a.workdir, "checks_geometry_friction.png"))
    if any(have(p) for p in ("SC9_G45", "SC9S2_G45", "SC18_G45", "SC10_G30")):
        print("\n(o) 2x2x2 periodic blocks, res 10, tension only: cell-to-cell density scatter")
        print(f"{'case':5s} {'':34s} {'peak':>6s} {'e_peak':>7s} {'90 %':>6s} {'70 %':>6s} {'bonds left':>10s}")
        fig6, ax6 = plt.subplots(1, 2, figsize=(13, 5.2))
        sets = (("G30", ax6[0], (("T1R_", "single cell, uniform", ":"), ("SC10_", "2x2x2, scatter 0.10", "-"))),
                ("G45", ax6[1], (("T1R_", "single cell, uniform", ":"), ("T2_", "2x2x2, uniform", "-."),
                                 ("SC9_", "2x2x2, scatter 0.09", "-"), ("SC9S2_", "2x2x2, scatter 0.09, seed 2", "--"),
                                 ("SC18_", "2x2x2, scatter 0.18", (0, (5, 1, 1, 1))))))
        for lab, ax, variants in sets:
            c = cols[lab[1:]]
            e, s_ = test[lab][:2]
            ax.plot(100 * e, s_, color=c, lw=2.4, alpha=0.4, label=f"test {lab}")
            pk, ep, e90, e70 = drops(e, s_)
            print(f"{lab:5s} {'test':34s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}%")
            for pre, name, ls in variants:
                if not have(pre + lab):
                    continue
                e, s_, bf = run(pre + lab)
                if e.max() < 0.01:
                    continue
                ax.plot(100 * e, s_, color=c, lw=1.4, ls=ls, label=f"{lab} {name}")
                pk, ep, e90, e70 = drops(e, s_)
                print(f"{lab:5s} {name:34s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}% "
                      f"{100 * bf[-1]:9.1f}%" + ("" if e.max() > 0.149 else f"  (run at {100 * e.max():.1f} %)"))
                rows.append(dict(check="density_scatter", case=f"{pre}{lab}", peak=pk, e_peak=ep, e_90=e90,
                                 e_70=e70, bonds_left=bf[-1]))
            ax.set_title(f"({'o' if lab == 'G30' else 'p'}) {lab}: cell-to-cell density scatter, res 10")
            style(ax)
            ax.set_ylim(0, 620)
            ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
        fig6.text(0.01, 0.01, f"Runs scaled to a bulk yield of {a.bulk_yield:g} MPa, bulk hardening 1 GPa, break "
                  "strain 0.125, tension only. Scatter: local density x (1 + s h), h a smooth random field "
                  "(correlation 0.5 cell); s 0.09-0.10 matches the measured wall-thickness spread.",
                  fontsize=8.5, color="#6b6b6b")
        fig6.tight_layout(rect=(0, 0.04, 1, 1))
        fig6.savefig(os.path.join(a.workdir, "checks_scatter.png"), dpi=130)
        print("wrote", os.path.join(a.workdir, "checks_scatter.png"))
    if any(have(p) for p in ("F5_G45", "F5SC9_G45")):
        print("\n(q) finite 5x5x5 G45 cubes (the 10 mm test cube), res 10, tension only, free sides, bonded grips")
        print(f"{'case':5s} {'':34s} {'peak':>6s} {'e_peak':>7s} {'90 %':>6s} {'70 %':>6s} {'bonds left':>10s}"
              f" {'@14.5%':>7s}")
        fig7, ax = plt.subplots(figsize=(8, 5.4))
        c = cols["45"]
        e, s_ = test["G45"][:2]
        ax.plot(100 * e, s_, color=c, lw=2.4, alpha=0.4, label="test G45")
        pk, ep, e90, e70 = drops(e, s_)
        print(f"{'G45':5s} {'test':34s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}% {'':10s}"
              f" {at(e, s_, 0.145):7.0f}")
        for pre, name, ls in (("T1R_", "periodic cell, uniform", ":"), ("T2_", "periodic 2x2x2, uniform", "-."),
                              ("SC9_", "periodic 2x2x2, scatter 0.09", (0, (5, 1, 1, 1))),
                              ("F5_", "finite 5x5x5, uniform", "-"), ("F5SC9_", "finite 5x5x5, scatter 0.09", "--")):
            if not have(pre + "G45"):
                continue
            e, s_, bf = run(pre + "G45")
            if e.max() < 0.01:
                continue
            ax.plot(100 * e, s_, color=c if pre.startswith("F5") else "#6b6b6b", lw=1.6 if pre.startswith("F5") else 1.1,
                    ls=ls, label=f"G45 {name}")
            pk, ep, e90, e70 = drops(e, s_)
            print(f"{'G45':5s} {name:34s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}% "
                  f"{100 * bf[-1]:9.1f}% {at(e, s_, 0.145):7.0f}" +
                  ("" if e.max() > 0.149 else f"  (run at {100 * e.max():.1f} %)"))
            rows.append(dict(check="finite_cube", case=f"{pre}G45", peak=pk, e_peak=ep, e_90=e90, e_70=e70,
                             bonds_left=bf[-1], s_145=at(e, s_, 0.145)))
        ax.set_title("(q) G45: finite 5x5x5 cube against periodic cells and blocks, res 10")
        style(ax)
        ax.set_ylim(0, 620)
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
        fig7.text(0.01, 0.01, f"Runs scaled to a bulk yield of {a.bulk_yield:g} MPa, bulk hardening 1 GPa, break "
                  "strain 0.125, tension only.\nFinite cubes: free sides, bonded grip layers; scatter as in (o).",
                  fontsize=8.5, color="#6b6b6b")
        fig7.tight_layout(rect=(0, 0.06, 1, 1))
        fig7.savefig(os.path.join(a.workdir, "checks_finite.png"), dpi=130)
        print("wrote", os.path.join(a.workdir, "checks_finite.png"))
    if have("RP_G45"):
        # (r) random packing: G45 variants (left), blind on G30, P30, P45 (right)
        print("\n(r) random packing instead of the FCC lattice (meso_tpms.py --packing rcp / shell, --wall constant)")
        print(f"{'case':5s} {'':40s} {'peak':>6s} {'e_peak':>7s} {'90 %':>6s} {'70 %':>6s} {'bonds left':>10s}"
              f" {'@14.5%':>7s}")
        fig8, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.4))

        def line(axx, lab, name, **kw):
            e, s_, bf = run(lab)
            axx.plot(100 * e, s_, **kw)
            pk, ep, e90, e70 = drops(e, s_)
            print(f"{lab.split('_')[-1]:5s} {name:40s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}% "
                  f"{100 * bf[-1]:9.1f}% {at(e, s_, 0.145):7.0f}")
            rows.append(dict(check="packing", case=lab, peak=pk, e_peak=ep, e_90=e90, e_70=e70,
                             bonds_left=bf[-1], s_145=at(e, s_, 0.145)))

        def tline(axx, lab, c):
            e, s_ = test[lab][:2]
            axx.plot(100 * e, s_, color=c, lw=2.4, alpha=0.35, label=f"test {lab}")
            pk, ep, e90, e70 = drops(e, s_)
            print(f"{lab:5s} {'test':40s} {pk:6.0f} {100 * ep:6.1f}% {100 * e90:5.1f}% {100 * e70:5.1f}% {'':10s}"
                  f" {at(e, s_, 0.145):7.0f}")
        blue, grey, orange = "#0f4a96", "#6b6b6b", "#d9822b"
        tline(ax, "G45", blue)
        line(ax, "T1R_G45", "FCC lattice (current model)", color=grey, lw=1.4, ls=":", label="FCC lattice")
        for pre, name, kw in (("FW_", "FCC, constant-thickness wall", dict(color=grey, lw=1.0, ls="--")),
                              ("RP_", "random packing, seed 0", dict(color=blue, lw=1.5, ls="-")),
                              ("RPS1_", "random packing, seed 1", dict(color=blue, lw=0.9, ls="-")),
                              ("RPS2_", "random packing, seed 2", dict(color=blue, lw=0.9, ls="-")),
                              ("RP2_", "random packing, periodic 2x2x2", dict(color=blue, lw=1.3, ls="-.")),
                              ("RPW_", "random packing, constant-thickness wall", dict(color=blue, lw=1.0, ls="--")),
                              ("SH_", "shell packing (follows the wall), seed 0", dict(color=orange, lw=1.4)),
                              ("SHS1_", "shell packing, seed 1", dict(color=orange, lw=0.9)),
                              ("SHS2_", "shell packing, seed 2", dict(color=orange, lw=0.9))):
            if have(pre + "G45"):
                one = pre in ("FW_", "RP_", "RP2_", "RPW_", "SH_")
                line(ax, pre + "G45", name, label=name.split(", seed")[0] if one else None, **kw)
        ax.set_title("(r) G45 cell, res 10: particle packing and wall shape")
        bcol = {"G30": "#4a8fdc", "P30": "#2e8b57", "P45": "#7a3d9a"}
        for lab, c in bcol.items():
            if not have("RP_" + lab):
                continue
            tline(bx, lab, c)
            fcc = "T1R_" + lab if have("T1R_" + lab) else "T1_" + lab
            line(bx, fcc, "FCC lattice", color=c, lw=1.2, ls=":", label=f"{lab} FCC")
            line(bx, "RP_" + lab, "random packing (blind)", color=c, lw=1.5, label=f"{lab} random packing")
        bx.set_title("(r) blind: G30 (res 10), P30 and P45 (res 14)")
        for axx, loc in ((ax, "lower left"), (bx, "upper right")):
            style(axx)
            axx.set_ylim(0, 620)
            axx.legend(frameon=False, fontsize=8, loc=loc)
        fig8.text(0.01, 0.01, f"Runs scaled to a bulk yield of {a.bulk_yield:g} MPa, bulk hardening 1 GPa, tension-only "
                  "breaking; FCC break strain 0.125, random and shell packings 0.104 (both fail a tension bar at 9.9 %).",
                  fontsize=8.5, color="#6b6b6b")
        fig8.tight_layout(rect=(0, 0.04, 1, 1))
        fig8.savefig(os.path.join(a.workdir, "checks_packing.png"), dpi=130)
        print("wrote", os.path.join(a.workdir, "checks_packing.png"))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(a.workdir, "checks.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", os.path.join(a.workdir, "checks.png"))


if __name__ == "__main__":
    main()
