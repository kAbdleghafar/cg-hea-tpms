#!/usr/bin/env python3
"""Cyclic (fatigue) loading of the mesoscale lattices of meso_tpms.py, and its analysis.

Stress-controlled cycling of a periodic lattice, R = sigma_min / sigma_max (compression positive):
the box is compressed along z at a constant engineering rate until the stress reaches sigma_max,
then released at the same rate until it falls to sigma_min, and so on (x and y at zero stress).
0 <= R < 1 is compression-compression (lattices); R < 0 reverses into tension (R = -1: fully
reversed, e.g. a solid coupon to check the damage law against Coffin-Manson). The run ends after
the requested cycles or when the strain reaches the collapse limit (in tension: -limit).

    python3 meso_tpms.py build ... --periodic --fatigue --fatigue-smax 45 --fatigue-r 0.1 \\
        --fatigue-cycles 40 [--fatigue-damage cm 0.25 2] --out RUN
    lmp -in RUN/in.fatigue                       (patched LAMMPS)
    python3 meso_fatigue.py analyze RUN [RUN ...] [--csv cycles.csv] [--plot sn.png]

Bond damage (--fatigue-damage, LAMMPS bond keyword fatigue/damage of
patches/lammps-bpm-hybrid-history.patch, item 9). The plastic bonds of --yield-stress keep a damage
D in [0, 1]. A damaged bond is softer in tension only, k (1 - D) (cracks close in compression),
breaks in tension at ecrit (1 - D), and fails at D = 1 whatever its sign, together with the
pair's non-yielding overlay bond of --hardening. Two laws:

  cm EF M         per reversal of the bond's slip direction, the slip range of the half cycle just
                  closed adds (range / (2 EF))^M. This is Coffin-Manson,
                  range / 2 = EF (2 N_f)^c with c = -1/M, applied to each bond: under a constant
                  slip range a bond fails after N_f = (range / (2 EF))^(-M) / 2 cycles. Slip in one
                  direction only (monotonic loading, the first loading of a cycle test) does not
                  damage, so monotonic runs are unchanged. EF and M are bond-level parameters, to be
                  calibrated (a solid coupon against the alloy's Coffin-Manson law is the natural
                  first step); bulk values are a starting point only.
  pcum A B PTHR   D = A max(0, p_cum - PTHR)^B with p_cum the cumulative |slip| (the first
                  proposal; kept for comparison). It damages the first loading too unless PTHR
                  exceeds the slip of a monotonic run, and with p_cum growing linearly per cycle
                  N_f ~ 1 / slip range for any B (a Coffin-Manson exponent of -1 only).

Outputs of in.fatigue: stress_strain.txt (step strain stress lateral_strain bonds ke cycle, plus
D_max D_sum with damage), cycles.txt (one line per peak and per valley) and tpms.dump (a frame at
every peak with --fatigue-dump peak, the default).
"""
import argparse
import csv
import json
import os

import numpy as np

CAP = 0.20          # strain cap of one half cycle (the stress target is normally reached long before)
HALT_EVERY = 10     # steps between checks of the stress target


def damage_keyword(spec):
    """bond keyword from --fatigue-damage MODE values... (strings or numbers)."""
    if not spec:
        return ""
    mode, vals = str(spec[0]), [float(v) for v in spec[1:]]
    if mode == "cm":
        if len(vals) != 2 or min(vals) <= 0:
            raise ValueError("--fatigue-damage cm needs EF > 0 and M > 0")
    elif mode == "pcum":
        if len(vals) != 3 or vals[0] < 0 or vals[1] <= 0 or vals[2] < 0:
            raise ValueError("--fatigue-damage pcum needs ALPHA >= 0, BETA > 0, PTHR >= 0")
    else:
        raise ValueError("--fatigue-damage mode must be cm or pcum")
    return " fatigue/damage " + mode + "".join(f" {v:.8g}" for v in vals)


def loop_input(smax, r, cycles, max_strain, erate, nout, ndump, dump="peak", damage=False, unit_note=""):
    """LAMMPS input that cycles a periodic lattice set up by meso_tpms.write() (variables strn, stress,
    lat, bonds, lz0, erate, computes pv, ke, nb) between sigma_max = smax and sigma_min = r smax
    (units of E_s, compression positive)."""
    if not -1 <= r < 1:
        raise ValueError("--fatigue-r must be in [-1, 1)")
    if smax <= 0:
        raise ValueError("--fatigue-smax must be > 0")
    dcols = " c_dmax c_dsum" if damage else ""
    dhead = " D_max D_sum" if damage else ""
    dcomp = ("compute         bdmg all bond/local b4                         # bond damage D (plastic bonds)\n"
             "compute         dmax all reduce max c_bdmg inputs local\n"
             "compute         dsum all reduce sum c_bdmg inputs local\n") if damage else ""
    dprint = " $(c_dmax:%.4g) $(c_dsum:%.6g)" if damage else ""
    out = f"""
# ---- stress-controlled cycling: sigma_max {smax:.6g}, sigma_min {r * smax:.6g} (R = {r:g}; units of E_s{unit_note}) ----
variable        smax equal {smax:.8g}
variable        smin equal {r * smax:.8g}
variable        emax equal {max_strain:g}                      # collapse: stop at this strain
variable        vz   equal ${{erate}}*${{lz0}}                 # box speed: constant engineering rate
variable        nhalf equal round({CAP:g}/(${{erate}}*dt))      # step cap of a half cycle
variable        cyc  equal 0
{dcomp}fix             ss all ave/time 1 1 {nout} v_strn v_stress v_lat v_bonds c_ke v_cyc{dcols} &
                file stress_strain.txt title2 "# step strain stress(E_s) lateral_strain bonds ke cycle{dhead}"
thermo_style    custom step v_cyc v_strn v_stress v_lat v_bonds c_ke{dcols}
thermo          {ndump}
print           "# cycle half step strain stress(E_s) lateral_strain bonds{dhead}" file cycles.txt screen no
"""
    if dump == "continuous":
        out += (f"dump            d1 all custom {ndump} tpms.dump id type x y z c_nb\n"
                "dump_modify     d1 sort id\n")
    out += f"""
variable        c loop {int(cycles)}
label           cycle
variable        cyc equal ${{c}}
# loading: compress to sigma_max (or to the collapse strain)
fix             def all deform 1 z vel -${{vz}} remap x
fix             hhi all halt {HALT_EVERY} v_stress >= ${{smax}} error continue message no
fix             hcap all halt {HALT_EVERY} v_strn >= ${{emax}} error continue message no
run             ${{nhalf}}
unfix           hhi
unfix           hcap
unfix           def
print           "${{c}} peak $(step) $(v_strn:%.6g) $(v_stress:%.6g) $(v_lat:%.6g) $(v_bonds){dprint}" append cycles.txt screen no
"""
    if dump == "peak":
        out += "write_dump      all custom tpms.dump id type x y z c_nb modify sort id append yes\n"
    out += f"""if              "$(v_strn) >= ${{emax}}" then "print 'COLLAPSE in cycle ${{c}}'" "jump SELF done"
# unloading: release to sigma_min
fix             def all deform 1 z vel ${{vz}} remap x
fix             hlo all halt {HALT_EVERY} v_stress <= ${{smin}} error continue message no
fix             hz all halt {HALT_EVERY} v_strn <= {0.0 if r >= 0 else -max_strain:g} error continue message no
run             ${{nhalf}}
unfix           hlo
unfix           hz
unfix           def
print           "${{c}} valley $(step) $(v_strn:%.6g) $(v_stress:%.6g) $(v_lat:%.6g) $(v_bonds){dprint}" append cycles.txt screen no
""" + ("" if r >= 0 else f"""if              "$(v_strn) <= -${{emax}}" then "print 'COLLAPSE (tension) in cycle ${{c}}'" "jump SELF done"
""") + f"""next            c
jump            SELF cycle
label           done
print           "fatigue run finished: $(v_cyc) cycles, strain $(v_strn:%.4g)"
"""
    return out


# ---------------------------------------------------------------------------------------------- analysis

def read_cycles(d):
    """Per-cycle measures of a finished (or interrupted) in.fatigue run in directory d."""
    meta = json.load(open(os.path.join(d, "meso.json")))
    fat = meta.get("fatigue", {})
    gpa = fat.get("E_s_GPa") or (meta.get("units") or {}).get("E_s_GPa")
    sc = 1000.0 * gpa if gpa else 1.0                               # stress: MPa with --E-s, else E_s
    ss = np.loadtxt(os.path.join(d, "stress_strain.txt"), comments="#", ndmin=2)
    rows = [l.split() for l in open(os.path.join(d, "cycles.txt")) if l.strip() and not l.startswith("#")]
    pk = {int(w[0]): w for w in rows if w[1] == "peak"}
    va = {int(w[0]): w for w in rows if w[1] == "valley"}
    smax = fat.get("smax", np.nan)
    smin = fat.get("r", 0.0) * smax
    emax = fat.get("max_strain", np.inf)
    # elastic modulus of the first loading (10-40 % of sigma_max), for the plastic strain range
    first = ss[ss[:, 0] <= int(pk[min(pk)][2])] if pk else ss[:0]
    w = (first[:, 2] > 0) & (first[:, 2] < 0.4 * smax) & (first[:, 1] > 0)       # line through the origin
    E0 = np.sum(first[w, 1] * first[w, 2]) / np.sum(first[w, 1] ** 2) if w.any() else np.nan
    bonds0 = 2 * meta["n_bonds"] if meta.get("overlay") else meta["n_bonds"]
    out = []
    prev_valley_step = 0
    for c in sorted(pk):
        p = pk[c]
        step_p, eps_p, sig_p = int(p[2]), float(p[3]), float(p[4])
        row = dict(cycle=c, eps_max=eps_p, sigma_peak=sig_p * sc, bonds_peak=float(p[6]),
                   collapsed=bool(eps_p >= emax or sig_p < 0.999 * smax))
        if len(p) > 7:
            row["D_max"] = float(p[7]) if float(p[7]) > -1e19 else np.nan      # -1e20: no bonds left
        if c in va:
            v = va[c]
            step_v, eps_v, sig_v = int(v[2]), float(v[3]), float(v[4])
            row.update(eps_min=eps_v, bonds=float(v[6]))
            # plastic strain range of the half cycle: total range less the elastic part (first-loading E)
            row["deps_p"] = (eps_p - eps_v) - (sig_p - sig_v) / E0
            if smin < 0 and (eps_v <= -emax or sig_v > smin + 1e-3 * abs(smin)):
                row["collapsed"] = True
            row["E_unl"] = ((sig_p - sig_v) * sc / (eps_p - eps_v) / (1000.0 if gpa else 1.0)
                            if eps_p > eps_v else np.nan)                    # GPa with --E-s
            # dissipated work of the cycle: loop integral of sigma d(eps), valley(c-1) -> peak -> valley(c)
            m = (ss[:, 0] >= prev_valley_step) & (ss[:, 0] <= step_v)
            e, s = ss[m, 1], ss[m, 2]
            # (cycle 1 starts from zero load: it includes the first loading, not a closed loop)
            row["W"] = float(np.sum(0.5 * (s[1:] + s[:-1]) * np.diff(e))) * sc * (1000.0 if gpa else 1.0)
            prev_valley_step = step_v
        row["broken_bonds"] = bonds0 - row.get("bonds", row["bonds_peak"])
        out.append(row)
    first = out[0]["eps_max"] if out else np.nan
    for r in out:
        r["ratchet"] = r["eps_max"] - first
    nf = next((r["cycle"] for r in out if r["collapsed"]), None)
    return meta, out, nf


def summary(d):
    meta, rows, nf = read_cycles(d)
    fat = meta.get("fatigue", {})
    gpa = fat.get("E_s_GPa") or (meta.get("units") or {}).get("E_s_GPa")
    sc = 1000.0 * gpa if gpa else 1.0
    out = dict(run=os.path.basename(os.path.normpath(d)), smax=fat.get("smax", np.nan) * sc,
                R=fat.get("r"), damage=" ".join(str(v) for v in (fat.get("damage") or [])) or "none",
                cycles_run=len(rows), N_f=nf, eps_max_first=rows[0]["eps_max"] if rows else np.nan,
                eps_max_last=rows[-1]["eps_max"] if rows else np.nan,
                E_unl_first=rows[0].get("E_unl", np.nan) if rows else np.nan,
                E_unl_last=next((r["E_unl"] for r in reversed(rows) if "E_unl" in r), np.nan),
                broken_bonds=rows[-1]["broken_bonds"] if rows else 0,
                D_max=rows[-1].get("D_max", np.nan) if rows else np.nan, units="MPa" if gpa else "E_s")
    # Coffin-Manson check (cm damage): the life the input law gives at the run's mid-life plastic strain
    # range, N_CM = (deps_p / (2 EF))^(-M) / 2, and the EF that would make the run last N_CM cycles
    # (N_f scales as EF^M at a fixed range): EF_match = EF (N_CM / N_f)^(1/M). Meaningful for a
    # homogeneous coupon at R = -1, whose range is the bonds' slip range. It corrects EF at the input M
    # only; examples/fatigue/calibrate_cm.py fits the coupons' life exponent too and corrects both.
    dmg = fat.get("damage") or []
    dp = [r["deps_p"] for r in rows if "deps_p" in r and not r["collapsed"]]
    out["deps_p_mid"] = float(np.median(dp[len(dp) // 4: max(len(dp) // 4 + 1, 3 * len(dp) // 4)])) if dp else np.nan
    if dmg and dmg[0] == "cm" and out["deps_p_mid"] > 0:
        ef, m = float(dmg[1]), float(dmg[2])
        out["N_CM"] = 0.5 * (out["deps_p_mid"] / (2 * ef)) ** (-m)
        if nf:
            out["EF_match"] = ef * (out["N_CM"] / nf) ** (1 / m)
    return out


def analyze(dirs, csv_path=None, plot=None):
    sums = []
    allrows = []
    for d in dirs:
        meta, rows, nf = read_cycles(d)
        s = summary(d)
        sums.append(s)
        u = s["units"]
        print(f"\n{d}: sigma_max {s['smax']:.4g} {u}, R {s['R']}, damage {s['damage']}; "
              + (f"COLLAPSE in cycle {nf}" if nf else f"{len(rows)} cycles, no collapse"))
        wu, eu = ("kJ/m3", "GPa") if u == "MPa" else ("E_s", "E_s")
        print(f"  E_unl: secant unloading modulus ({eu}); W: dissipated work per cycle ({wu})")
        print(f"  {'cyc':>4} {'eps_max%':>9} {'eps_min%':>9} {'ratchet%':>9} {'deps_p%':>8} {'E_unl':>9} "
              f"{'W':>9} {'broken':>7} {'D_max':>6}")
        for r in rows:
            print(f"  {r['cycle']:4d} {100 * r['eps_max']:9.3f} {100 * r.get('eps_min', np.nan):9.3f} "
                  f"{100 * r['ratchet']:9.3f} {100 * r.get('deps_p', np.nan):8.3f} {r.get('E_unl', np.nan):9.4g} "
                  f"{r.get('W', np.nan):9.3g} "
                  f"{r['broken_bonds']:7.0f} {r.get('D_max', np.nan):6.3f}")
            allrows.append(dict(run=s["run"], **r))
    cmr = [s for s in sums if "N_CM" in s]
    if cmr:
        print(f"\nCoffin-Manson check (cm damage; mid-life plastic strain range deps_p):")
        print(f"  {'run':>16} {'deps_p%':>8} {'N_f':>6} {'N_CM':>9} {'EF_match':>9}")
        for s in cmr:
            print(f"  {s['run']:>16} {100 * s['deps_p_mid']:8.3f} {str(s['N_f'] or '>' + str(s['cycles_run'])):>6} "
                  f"{s['N_CM']:9.4g} {s.get('EF_match', np.nan):9.4g}")
    if csv_path and allrows:
        keys = list(dict.fromkeys(k for r in allrows for k in r))
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(allrows)
        print(f"\nwrote {csv_path}")
    if plot and sums:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for s in sums:
            n = s["N_f"] or s["cycles_run"]
            ax.plot(n, s["smax"], "o" if s["N_f"] else ">", color="C0" if s["N_f"] else "C7", ms=7)
        ax.set_xscale("log")
        ax.set_xlabel("cycles to collapse (> run-out)")
        ax.set_ylabel(f"peak stress ({sums[0]['units']})")
        ax.set_title("S-N, stress-controlled")
        fig.tight_layout()
        fig.savefig(plot, dpi=150)
        print(f"wrote {plot}")
    return sums


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="per-cycle table of in.fatigue runs")
    an.add_argument("dirs", nargs="+")
    an.add_argument("--csv", help="write the per-cycle measures of all runs to this CSV file")
    an.add_argument("--plot", help="write an S-N plot (peak stress vs cycles to collapse) to this PNG file")
    a = ap.parse_args()
    if a.cmd == "analyze":
        analyze(a.dirs, a.csv, a.plot)


if __name__ == "__main__":
    main()
