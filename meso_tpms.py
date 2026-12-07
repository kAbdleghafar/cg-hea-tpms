#!/usr/bin/env python3
"""
meso_tpms.py - mesoscale (bonded-particle) compression model of TPMS lattices, network or sheet.

Model
  The solid of the TPMS block (nx x ny x nz cells) is filled with particles on an FCC lattice
  (cubic lattice cell a = cell edge / res). Central springs join each particle to its 12 first
  (k1) and 6 second (k2 = k1/4) neighbours (LAMMPS bond_style bpm/spring, damped, optionally
  breakable). With k2 = k1/4 the bonded material is exactly isotropic (Zener A = 1) with
  E = 2.5 k1/a and Poisson ratio 0.25 - the largest a pair-bond lattice can reach. Units are
  normalised: cell edge = 1 length unit, solid modulus E_s = 1, solid density rho_s = 1, so
  stresses come out in units of E_s and times in units of tau = L_cell / sqrt(E_s / rho_s).
  Unbonded particles repel (pair_style bpm/spring) so collapsing struts can touch.

Test
  Uniaxial compression along z between two grips: the bottom face particles are fixed, the
  top face particles move down at a constant strain rate (dimensionless: erate * tau), the
  sides are free (shrink-wrapped box). Stress = platen force / nominal area; the run writes
  stress_strain.txt. A solid block (--surface solid) with the same set-up gives the reference
  modulus, so E*/E_s = E_lattice / E_solid.

    python3 meso_tpms.py build --surface gyroid --phase network --density 0.5 --cells 2 --res 20 --out gyroid_net
    python3 meso_tpms.py all --densities 0.4 0.5 0.6 --cells 2 --res 20 --out meso_all
    python3 meso_tpms.py analyze meso_all/*/stress_strain.txt --fit 0.002 0.01
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cg_hea_core as core

SURFACES = list(core.SURFACES)                     # gyroid diamond primitive neovius iwp fischer frd


def fcc_sites(n):
    """FCC sites in [0, n)^3 (lattice cell = 1)."""
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    g = np.array(np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")).reshape(3, -1).T
    return (g[:, None, :] + base[None]).reshape(-1, 3)


def build(surface="gyroid", phase="network", density=0.5, cells=(2, 2, 2), res=20, grip=0.6,
          break_strain=0.0, zeta=0.3):
    """Particles, bonds and grips of one specimen. Returns a dict (see write())."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    cells = np.array(cells, int)
    a = 1.0 / res                                   # FCC cubic cell (cell edge = 1)
    nmax = int(cells.max() * res)
    pos = fcc_sites(nmax) * a
    pos = pos[np.all(pos < cells - 1e-9, axis=1)] + a / 4     # inside the block, off the faces
    if surface == "solid":
        keep = np.ones(len(pos), bool); level = None; ph = "solid"
    else:
        f = core.SURFACES[surface](*(2 * np.pi * pos.T))
        ph = phase
        level = core.level_for_density(f, ph, density)
        keep = core.solid_mask(f, ph, level)
    pos = pos[keep]
    t = cKDTree(pos)
    p1 = t.query_pairs(a * 0.85, output_type="ndarray")             # first neighbours (a/sqrt2)
    p12 = t.query_pairs(a * 1.05, output_type="ndarray")
    d12 = np.linalg.norm(pos[p12[:, 0]] - pos[p12[:, 1]], axis=1)
    p2 = p12[d12 > a * 0.85]                                        # second neighbours (a)
    # keep the largest connected piece (floating bits carry no load)
    allp = np.vstack([p1, p2])
    g = coo_matrix((np.ones(len(allp)), (allp[:, 0], allp[:, 1])), shape=(len(pos),) * 2)
    nc, lab = connected_components(g, directed=False)
    big = lab == np.argmax(np.bincount(lab))
    newid = -np.ones(len(pos), int); newid[big] = np.arange(big.sum())
    pos = pos[big]
    p1 = newid[p1[big[p1[:, 0]] & big[p1[:, 1]]]]
    p2 = newid[p2[big[p2[:, 0]] & big[p2[:, 1]]]]
    z = pos[:, 2]
    types = np.ones(len(pos), int)
    types[z < z.min() + grip * a] = 2
    types[z > z.max() - grip * a] = 3
    if not ((types == 2).any() and (types == 3).any()):
        raise ValueError(f"{surface} {ph}: the solid does not reach both platens")
    # spring constants (per displacement) for E_s = 1: E = 2.5 k1 / a, k2 = k1 / 4
    k1, k2 = 0.4 * a, 0.1 * a
    m = a**3 / 4                                                   # rho_s = 1
    g1 = zeta * 2 * np.sqrt(k1 * m / 2)
    g2 = zeta * 2 * np.sqrt(k2 * m / 2)
    w = np.sqrt((12 * k1 + 6 * k2) / m)
    vol_box = np.prod(cells)
    return dict(pos=pos, types=types, bonds=[p1, p2], a=a, m=m, k=(k1, k2), gamma=(g1, g2),
                ecrit=break_strain if break_strain > 0 else 1e6, dt=0.1 / w, cells=cells.tolist(),
                surface=surface, phase=ph, level=level, density_target=density,
                density=len(pos) * m / vol_box, removed=int((~big).sum()), res=res,
                grips=(int((types == 2).sum()), int((types == 3).sum())))


def write(s, out, erate=1e-3, strain=0.05, dump_every=0.01):
    os.makedirs(out, exist_ok=True)
    pos, types, (b1, b2) = s["pos"], s["types"], s["bonds"]
    pad = 2 * s["a"]
    lo, hi = pos.min(0) - pad, pos.max(0) + pad
    with open(os.path.join(out, "tpms.data"), "w") as f:
        f.write(f"mesoscale TPMS {s['surface']} {s['phase']} rho={s['density']:.4f} "
                f"cells={s['cells']} res={s['res']}\n\n")
        f.write(f"{len(pos)} atoms\n{len(b1) + len(b2)} bonds\n3 atom types\n2 bond types\n"
                f"30 extra bond per atom\n60 extra special per atom\n\n")
        for k, ax in enumerate("xyz"):
            f.write(f"{lo[k]:.6f} {hi[k]:.6f} {ax}lo {ax}hi\n")
        f.write("\nMasses\n\n" + "".join(f"{t} {s['m']:.8g}\n" for t in (1, 2, 3)))
        f.write("\nAtoms # bond\n\n")
        f.writelines(f"{i+1} 1 {t} {x:.6f} {y:.6f} {z:.6f}\n" for i, (t, (x, y, z)) in
                     enumerate(zip(types, pos)))
        f.write("\nBonds\n\n")
        k = 0
        for bt, bb in ((1, b1), (2, b2)):
            f.writelines(f"{k + j + 1} {bt} {i + 1} {l + 1}\n" for j, (i, l) in enumerate(bb))
            k += len(bb)
    k1, k2 = s["k"]; g1, g2 = s["gamma"]; dt = s["dt"]
    nsteps = int(round(strain / (erate * dt)))
    nout = max(10, int(round(0.001 / (erate * dt))))
    ndump = max(nout, 100 * int(round(dump_every / (erate * dt) / 100)))
    with open(os.path.join(out, "in.compress"), "w") as f:
        f.write(f"""# Mesoscale compression of a TPMS block (meso_tpms.py): {s['surface']} {s['phase']},
# relative density {s['density']:.4f}, {s['cells']} cells, FCC res {s['res']} per cell.
# Normalised units: cell edge = 1, E_s = 1, rho_s = 1 (stress in units of E_s, time in
# tau = L_cell / sqrt(E_s/rho_s)). Bonded material: isotropic, E = 1, Poisson ratio 0.25.
#   lmp -in in.compress                       (override: -var erate 2.5e-4 -var strain 0.1)
variable        erate  index {erate:g}        # dimensionless strain rate (per tau)
variable        strain index {strain:g}
units           lj
dimension       3
boundary        s s s
atom_style      bond
newton          on off
comm_modify     vel yes cutoff {3 * s['a']:.6g}
special_bonds   lj 0.0 1.0 1.0 coul 1.0 1.0 1.0
read_data       tpms.data
bond_style      bpm/spring{' break no smooth no' if s['ecrit'] > 1e5 else ''}
bond_coeff      1 {k1:.8g} {min(s['ecrit'], 1.0):g} {g1:.8g}       # first neighbours  (k, critical strain, damping)
bond_coeff      2 {k2:.8g} {min(s['ecrit'], 1.0):g} {g2:.8g}       # second neighbours
pair_style      bpm/spring
pair_coeff      * * {k1:.8g} {s['a'] / np.sqrt(2):.8g} {g1:.8g}    # repulsion between unbonded particles
neighbor        {0.3 * s['a']:.6g} bin
neigh_modify    every 1 delay 0 check yes
timestep        {dt:.6g}

group           gripB type 2
group           gripT type 3
group           mobile type 1
variable        zB  equal bound(gripB,zmax)
variable        zT  equal bound(gripT,zmin)
variable        Lg  equal ${{zT}}-${{zB}}
variable        A0  equal {s['cells'][0] * s['cells'][1]:g}       # nominal area (block footprint, cell edge = 1)
variable        H   equal bound(all,zmax)-bound(all,zmin)
variable        zM1 equal $(bound(all,zmin)+0.4*v_H)
variable        zM2 equal $(bound(all,zmin)+0.6*v_H)
region          rM block INF INF INF INF ${{zM1}} ${{zM2}}
group           band region rM
compute         rg band gyration
variable        rxy equal sqrt(c_rg[1]+c_rg[2])
thermo_style    custom step v_rxy
run             0 post no
variable        rxy0 equal $(v_rxy)

variable        vpush equal ${{erate}}*${{Lg}}
fix             mvB gripB move linear 0.0 0.0 0.0
fix             mvT gripT move linear 0.0 0.0 -${{vpush}}
fix             int mobile nve
velocity        mobile ramp vz 0.0 -${{vpush}} z ${{zB}} ${{zT}} sum yes     # no start-up shock

variable        d0    equal xcm(gripT,z)-xcm(gripB,z)
variable        d0f   equal ${{d0}}
variable        strn  equal (v_d0f-(xcm(gripT,z)-xcm(gripB,z)))/v_Lg
compute         fT gripT reduce sum fz
compute         fB gripB reduce sum fz
variable        force equal 0.5*(c_fT-c_fB)
variable        stress equal v_force/v_A0                              # compression positive, units of E_s
variable        lat   equal v_rxy/v_rxy0-1.0
compute         nb all nbond/atom
compute         nbt all reduce sum c_nb
variable        bonds equal c_nbt/2
compute         ke mobile ke
variable        nsteps equal round(${{strain}}/(${{erate}}*dt))
fix             ss all ave/time 1 1 {nout} v_strn v_stress v_lat v_bonds c_ke &
                file stress_strain.txt title2 "# step strain stress(E_s) lateral_strain bonds ke"
thermo_style    custom step v_strn v_stress v_lat v_bonds c_ke
thermo          {ndump}
dump            d1 all custom {ndump} tpms.dump id type x y z c_nb
dump_modify     d1 sort id
run             ${{nsteps}}
""")
    meta = {k: v for k, v in s.items() if k not in ("pos", "types", "bonds")}
    meta.update(n_particles=len(pos), n_bonds=len(b1) + len(b2), erate=erate, strain=strain,
                steps=nsteps, quasi_static_number=erate * float(np.ptp(pos[:, 2])))
    with open(os.path.join(out, "meso.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return meta


def fit(path, lo, hi):
    d = np.loadtxt(path, comments="#", ndmin=2)
    e, sg = d[:, 1], d[:, 2]
    m = (e >= lo) & (e <= hi)
    if m.sum() < 3:
        raise ValueError(f"{path}: fewer than 3 points between {lo} and {hi}")
    A = np.vstack([e[m], np.ones(m.sum())]).T
    (E, c), *_ = np.linalg.lstsq(A, sg[m], rcond=None)
    r2 = 1 - np.sum((sg[m] - A @ [E, c])**2) / max(np.sum((sg[m] - sg[m].mean())**2), 1e-30)
    lat = d[m, 3]
    nu = np.polyfit(e[m], lat, 1)[0] if np.ptp(lat) > 0 else float("nan")   # compression: both > 0
    return float(E), float(r2), float(nu), float(sg.max())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "all"):
        b = sub.add_parser(name)
        if name == "build":
            b.add_argument("--surface", default="gyroid", choices=SURFACES + ["solid"])
            b.add_argument("--phase", default="network", choices=["network", "sheet"])
            b.add_argument("--density", type=float, default=0.5)
        else:
            b.add_argument("--surfaces", nargs="+", default=SURFACES, choices=SURFACES)
            b.add_argument("--phases", nargs="+", default=["network", "sheet"])
            b.add_argument("--densities", nargs="+", type=float, default=[0.5])
        b.add_argument("--cells", nargs="+", type=int, default=[2], help="cells per side (1 or 3 values)")
        b.add_argument("--res", type=int, default=20, help="FCC lattice cells per TPMS cell edge")
        b.add_argument("--erate", type=float, default=1e-3, help="strain rate per tau")
        b.add_argument("--strain", type=float, default=0.05)
        b.add_argument("--break-strain", type=float, default=0.0, help="bond failure strain (0 = elastic)")
        b.add_argument("--zeta", type=float, default=0.3, help="bond damping, fraction of critical")
        b.add_argument("--out", required=True)
    an = sub.add_parser("analyze")
    an.add_argument("files", nargs="+")
    an.add_argument("--fit", nargs=2, type=float, default=(0.002, 0.01))
    a = ap.parse_args()
    if a.cmd == "analyze":
        rows = []
        for p in a.files:
            meta = json.load(open(os.path.join(os.path.dirname(p), "meso.json")))
            E, r2, nu, smax = fit(p, *a.fit)
            rows.append((meta, E, r2, nu, smax, p))
        # reference: the solid block with the same resolution and cells (same rate if available)
        solids = [(m, E) for m, E, *_ in rows if m["surface"] == "solid"]

        def ref(m):
            same = [(s, E) for s, E in solids if s["res"] == m["res"] and s["cells"] == m["cells"]]
            rate = [E for s, E in same if s["erate"] == m["erate"]]
            return rate[0] if rate else (same[0][1] if same else None)
        print(f"{'case':34s} {'res':>4s} {'erate':>7s} {'rho':>6s} {'E/E_s':>8s} {'E*/E_solid':>10s} "
              f"{'R2':>6s} {'nu':>6s} {'max stress':>10s}")
        for m, E, r2, nu, smax, p in sorted(rows, key=lambda r: (r[0]["surface"] != "solid", r[0]["surface"],
                                                                 r[0]["phase"], r[0]["density"], r[0]["res"],
                                                                 -r[0]["erate"])):
            Er = ref(m)
            name = "solid block" if m["surface"] == "solid" else f"{m['surface']} {m['phase']}"
            print(f"{name:34s} {m['res']:4d} {m['erate']:7.1e} {m['density']:6.3f} {E:8.4f} "
                  f"{E / Er if Er else float('nan'):10.4f} {r2:6.3f} {nu:6.3f} {smax:10.4g}")
        if not solids:
            print("(add a --surface solid run to normalise by the solid block)")
        return
    cells = a.cells * 3 if len(a.cells) == 1 else a.cells
    combos = ([(a.surface, a.phase, a.density)] if a.cmd == "build" else
              [("solid", "solid", 1.0)] +                  # reference block, same set-up
              [(s, p, d) for s in a.surfaces for p in a.phases for d in a.densities])
    for surf, ph, dens in combos:
        out = a.out if a.cmd == "build" else os.path.join(
            a.out, "solid" if surf == "solid" else f"{surf}_{ph}_rho{int(round(100 * dens)):03d}")
        try:
            s = build(surf, ph, dens, cells, a.res, break_strain=a.break_strain, zeta=a.zeta)
        except ValueError as e:
            print(f"SKIP {e}")
            continue
        m = write(s, out, a.erate, a.strain)
        print(f"{out:40s} {m['n_particles']:>9,d} particles {m['n_bonds']:>10,d} bonds  rho {m['density']:.3f}"
              f"  removed {m['removed']}  steps {m['steps']:,}  erate*H {m['quasi_static_number']:.2g}")


if __name__ == "__main__":
    main()
