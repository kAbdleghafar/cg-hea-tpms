#!/usr/bin/env python3
"""
meso_tpms.py - mesoscale (bonded-particle) compression model of TPMS lattices, network or sheet.

Model
  The solid of the TPMS (nx x ny x nz cells) is filled with particles on an FCC lattice (cubic
  lattice cell a = cell edge / res). Central damped springs join each particle to its 12 first
  (k1) and 6 second (k2 = k1/4) neighbours (LAMMPS BPM package). With k2 = k1/4 the bonded
  material is isotropic with E = 2.5 k1/a and Poisson ratio 0.25 (the Cauchy limit of pair
  bonds: C12 = C44). Options:
    --nu         Poisson ratio other than 0.25: adds the many-body volumetric bond term of
                 bpm/spring (volume/factor), which breaks C12 = C44; stiffnesses are rescaled so
                 E stays 1 (exact relation, see nu_coefficients).
    --yield-strain / --yield-stress
                 bond plasticity: every bonded pair is a perfectly plastic spring (bond_style
                 bpm/spring/plastic; its rest length follows the deformation once the bond strain
                 exceeds the yield strain) in parallel with a non-yielding spring (bpm/spring) of
                 the same pair. The plastic springs carry the shear stiffness G - G_o; the
                 non-yielding network carries the rest of the bulk modulus and a shear stiffness
                 G_o through its volumetric term, so any Poisson ratio >= 0.25 works and plastic
                 flow keeps the volume much better than plastic springs alone (dV -2.5 % at 10 %
                 strain for nu 0.37, -7.7 % for nu 0.25). With nu 0.25 and no hardening there is no
                 second network (plain perfectly plastic bonds).
    --hardening  linear strain hardening (slope dsigma/deps): sets G_o, the shear stiffness the
                 yielded solid keeps (calibration in hardening_shear).
                 Yield strengths and hardening are inputs, e.g. from a bulk compression test; the
                 calibrations (YIELD_FIT, HARD_FIT) are for periodic solids with --yield-scatter 0.5.
                 Runs with the second network never rebuild their neighbour lists (neigh_modify
                 once yes; see write()), which ignores new contacts between unbonded particles:
                 fine for small and moderate strains, not for densification. --rebuild lifts this
                 with LAMMPS patched by patches/lammps-bpm-hybrid-history.patch.
    --rebuild, --checkpoint  usual neighbour-list rebuilds (contacts, MPI; patched LAMMPS), and
                 restart files every given strain with in.resume: `meso_tpms.py resume DIR`
                 continues an interrupted run (serial lmp).
    --break-strain  brittle bond failure; --break-tension-only lets only stretched bonds break
                 (LAMMPS breaks |strain| > ecrit, compressed bonds too; needs the patch below).
    --break-triax D REF  break strain that depends on the local stress state (patched LAMMPS, bond
                 keyword break/triax; needs --nu != 0.25 for the volume term): ecrit x exp(-D (eta - REF)),
                 eta = local dilatation / bond strain, kept within 0.5-2.5x. Sheared or compacted walls
                 stretch further before cracking, as in Johnson-Cook failure loci. REF: eta of the
                 calibration tension bar at failure, so its elongation is unchanged.
    --friction MU  Coulomb friction between particles that touch without a bond (broken walls
                 pressed together). Without it the contact is a frictionless repulsion (pair
                 bpm/spring). With it: pair granular, the same normal spring and damping plus a
                 tangential spring capped at MU x normal force; particles become spheres that
                 can spin (atom_style bpm/sphere, fix nve/sphere). Needs --rebuild and LAMMPS
                 built with the GRANULAR package.
    --packing rcp  particles in a random close packing (Jodrey-Tory, packing fraction ~0.63) at the FCC
                 number density instead of the FCC lattice, bonded to all neighbours within RCP_CUTOFF
                 contact diameters (about 15 per particle) in RCP_BINS bond types by rest length. No
                 preferred directions; elastic stiffness, nu and flow stress calibrated against FCC
                 (RCP_FIT, RCP_NU_FIT, RCP_YIELD_FIT); the break strain needs its own calibration.
    --packing shell  a random packing that follows the sheet: the wall is the constant-thickness sheet
                 |distance to the midsurface f = 0| < t/2 (t for the density) and the particles (FCC number
                 density) are packed inside it with their centres kept t/2 - d/2 from the midsurface, so
                 the outer particles line both faces in smooth layers. Bonds and calibrations as rcp,
                 bond stiffness from a bulk RCP. --wall constant cuts FCC or RCP sites by the same wall.
    --poly SD    rcp / shell with mixed particle sizes (lognormal diameters, relative SD), which packs
                 denser and stops the shell packing from forming layers at the wall faces.
    --voxels     geometry from a voxel image (µCT scan) instead of a TPMS equation; with
                 --thickness-offset, --roughness, --porosity and --powder, printing defects on any
                 geometry (meso_geometry.py). `voxelize` writes a designed TPMS as an image.
  Units are normalised: cell edge = 1, solid modulus E_s = 1, solid density rho_s = 1, so
  stresses are in units of E_s and times in tau = L_cell / sqrt(E_s/rho_s). With --E-s (GPa),
  --rho-s (g/cm3) and --cell-size (m), the inputs and `analyze` also give GPa and 1/s.

Tests
  block (default): a finite block between two grips (bottom fixed, top moving at a constant
    strain rate along z), free sides; stress = platen force / nominal area. --offset shifts the
    TPMS pattern relative to the faces (where the faces cut the cell matters for small blocks).
  --periodic: an infinite lattice (periodic in x, y, z); the box is compressed along z with
    fix deform while x and y are held at zero stress (Berendsen barostat); stress = -p_zz, the
    homogenised stress of the lattice. No grips, no face effects.
  A solid run (--surface solid) with the same set-up gives the reference: E*/E_s = E / E_solid.
  --relax T: before loading, T tau of damped dynamics at zero strain (periodic box at zero stress on all
    three axes), so residual forces of the as-built packing fade. The spring model's geometry optimisation;
    FCC, rcp and shell packings start force-free anyway (rest lengths = built distances), --poly does not
    (unbonded small neighbours closer than the mean diameter). The model is athermal: no NPT equilibration.
  --fatigue (with --periodic): stress-controlled cycling between --fatigue-smax and R x that (--fatigue-r,
    --fatigue-cycles), in.fatigue instead of in.compress; --fatigue-damage cm EF M gives the plastic bonds a
    Coffin-Manson damage counted per slip reversal (patched LAMMPS). See meso_fatigue.py.

    python3 meso_tpms.py build --surface gyroid --phase network --density 0.5 --cells 2 --res 20 --out g
    python3 meso_tpms.py all --densities 0.4 0.5 0.6 --cells 2 --res 20 --out meso_all [--periodic]
    python3 meso_tpms.py analyze meso_all/*/stress_strain.txt --fit 0.002 0.01
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cg_hea_core as core

SURFACES = list(core.SURFACES)                     # gyroid diamond primitive neovius iwp fischer frd

# Volumetric bond term (bpm/spring volume/factor), a_v = c * k * r0 per bond type. Under a
# uniform strain it changes only the shear stiffness: with k2 = k1/4 (units k1/a)
#   G = 1 + c,  K = 5/3,  E = 15 (1 + c) / (6 + c),  nu = (3 - 2c) / (2 (6 + c))
# (checked with periodic solids: nu 0.2928 vs 0.2931 at c = -0.2, 0.3498 vs 0.3514 at -0.45).
# Bond plasticity: plastic springs (shear stiffness G_p = G - G_o) in parallel with non-yielding
# springs (shear G_o, volumetric term). Fitted on periodic solids (res 8, erate 2e-4, bond yield
# strains spread over x(1 +- 0.5)) for nu 0.25 and 0.37, linear in nu in between:
#   0.2 %-offset yield   sigma_y = A(nu) G_p eps_p + 0.049 G_o               (YIELD_FIT)
#   hardening (4-11.5 %) H = B(nu) (G_o - G_0(nu))                          (HARD_FIT)
#   nu 0.37: G_o 0.0127 / 0.020 / 0.031 -> H 1.08 / 2.17 / 3.68 GPa (x E_s/65.75 GPa),
#            yield 651 / 677 / 710 MPa; nu 0.25: G_o 0.0146 -> H 2.20 GPa, yield 602 MPa.
YIELD_FIT = {0.25: 3.42, 0.37: 4.05}                 # A(nu)
HARD_FIT = {0.25: (2.285, 0.0), 0.37: (2.164, 0.0051)}  # B(nu), G_0(nu)


def _fit_at(table, nu):
    """Linear interpolation in nu of a calibration table (end values held outside the range)."""
    (n0, v0), (n1, v1) = sorted(table.items())
    t = min(max((nu - n0) / (n1 - n0), 0.0), 1.0)
    return tuple(np.add(np.multiply(v0, 1 - t), np.multiply(v1, t))) if isinstance(v0, tuple) \
        else v0 * (1 - t) + v1 * t


def hardening_shear(H, nu):
    """Shear stiffness G_o of the non-yielding network for a hardening slope H (units of E_s)."""
    if H <= 0:
        return 0.0
    B, G0 = _fit_at(HARD_FIT, nu)
    return H / B + G0


def plastic_split(nu, G_o):
    """(G_p, k_o / a, c_o) for E = 1: plastic springs carry shear G_p, the non-yielding network
    (k2 = k1/4) the rest of K = 5/3 (k_p + k_o)/a and shear G_o = (1 + c_o) k_o / a."""
    G, Ks = 1 / (2 * (1 + nu)), 1 / (5 * (1 - 2 * nu))
    ko = Ks - G + G_o
    if ko < -1e-12 or G_o >= G:
        raise ValueError(f"bond plasticity needs nu >= 0.25 and G_o < G (nu {nu}, G_o {G_o:.4g})")
    return G - G_o, max(ko, 0.0), (G_o / ko - 1 if ko > 1e-12 else 0.0)


def fcc_sites(n):
    """FCC sites in [0, n)^3, or [0, nx) x [0, ny) x [0, nz) for n = (nx, ny, nz) (lattice cell = 1)."""
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    n = np.broadcast_to(np.asarray(n, int), (3,))
    g = np.array(np.meshgrid(*(np.arange(k) for k in n), indexing="ij")).reshape(3, -1).T
    return (g[:, None, :] + base[None]).reshape(-1, 3)


# Random close packing (--packing rcp): bond stiffness from the affine estimate mu = k sum(r0^2) / (15 V)
# (any isotropic bond network; FCC with k2 = k1/4 gives the same mu = k1/a), times a non-affine correction
# measured on periodic RCP solids (res 8, 2x2x2 cells, two seeds within 0.1 %): E 0.926 against 0.993 for
# FCC at the same rate, so RCP_FIT = 0.993 / 0.926. The volume term moves nu less than in FCC (nu 0.331
# instead of 0.339 at c(0.34)): the model is built with an affine nu of 0.25 + (nu - 0.25) / RCP_NU_FIT.
RCP_CUTOFF = 1.5                                   # bonds to neighbours within 1.5 contact diameters
RCP_FIT = 1.072                                    # stiffness factor
RCP_NU_FIT = 0.90                                  # (nu - 0.25) achieved / affine
# Bond plasticity on the same bond yield strain: the RCP solid flows 8 % lower than FCC at 3-8 % strain
# (Ti-6Al-4V settings, hardening 1 and 3 GPa, res 10 periodic), so its bond yield strains are x RCP_YIELD_FIT.
RCP_YIELD_FIT = 1.08
# Polydisperse packings (--poly): a periodic solid at poly 0.3 (res 8, 2x2x2 cells) gives E 0.961 and nu 0.336
# with the factors above, so at poly 0.3 the stiffness factor is x 1.033 and RCP_NU_FIT 0.856 (linear in poly
# in between, held beyond 0.3).
POLY_REF, POLY_FIT, POLY_NU_FIT = 0.3, 1.033, 0.856


def rcp_fits(poly=0.0):
    """(stiffness factor, nu factor) of a random packing with diameter SD `poly`."""
    w = min(max(poly, 0.0) / POLY_REF, 1.0)
    return RCP_FIT * (1 + (POLY_FIT - 1) * w), RCP_NU_FIT + (POLY_NU_FIT - RCP_NU_FIT) * w


RCP_BINS = 4                                       # bond types by rest length (volume term a_v ~ r0)


def poly_factors(rng, N, poly):
    """Diameter factors of a polydisperse packing: lognormal with relative SD `poly`, scaled to mean(f^3) = 1
    (the packing fraction formula of equal spheres holds); None for poly = 0 (equal spheres)."""
    if poly <= 0:
        return None
    f = np.exp(np.sqrt(np.log(1 + poly**2)) * rng.standard_normal(N))
    return f / np.mean(f**3) ** (1 / 3)


def rcp_pairs(tree, pos, diam, box=None):
    """Bonded pairs of a random packing: centres closer than RCP_CUTOFF x the pair's mean contact diameter
    (diam: scalar, or one diameter per particle for a polydisperse packing)."""
    if np.ndim(diam) == 0:
        return tree.query_pairs(RCP_CUTOFF * diam, output_type="ndarray")
    pp = tree.query_pairs(RCP_CUTOFF * diam.max(), output_type="ndarray")
    d = pos[pp[:, 0]] - pos[pp[:, 1]]
    if box is not None:
        d -= box * np.round(d / box)
    return pp[np.linalg.norm(d, axis=1) < RCP_CUTOFF * (diam[pp[:, 0]] + diam[pp[:, 1]]) / 2]


def rcp_sites(box, n, seed=0, phi0=0.70, shrink=0.99995, tol=0.005, maxit=40000, poly=0.0):
    """Random close packing of round(n V) particles in a periodic box (Jodrey-Tory style: overlaps of a
    shrinking diameter are pushed apart until the largest is below tol). Returns (positions, contact
    diameter); packing fraction about 0.63. poly > 0: polydisperse (lognormal diameters, relative SD poly),
    and the second value is the array of diameters."""
    from scipy.spatial import cKDTree
    box = np.asarray(box, float)
    N = int(round(n * box.prod()))
    rng = np.random.default_rng(seed)
    x = rng.random((N, 3)) * box
    fi = poly_factors(rng, N, poly)
    d = (6 * phi0 * box.prod() / (np.pi * N)) ** (1 / 3)
    for _ in range(maxit):
        p = cKDTree(x, boxsize=box).query_pairs(d if fi is None else d * fi.max(), output_type="ndarray")
        if not len(p):
            break
        dx = x[p[:, 0]] - x[p[:, 1]]
        dx -= box * np.round(dx / box)
        r = np.linalg.norm(dx, axis=1)
        ov = d - r if fi is None else np.maximum(d * (fi[p[:, 0]] + fi[p[:, 1]]) / 2 - r, 0)
        if ov.max() < tol * d:
            break
        mv = (0.5 * ov / np.maximum(r, 1e-12))[:, None] * dx
        dl = np.zeros_like(x)
        np.add.at(dl, p[:, 0], mv)
        np.add.at(dl, p[:, 1], -mv)
        x = (x + dl) % box
        d *= shrink
    return x, (d if fi is None else d * fi)


class MidSurface:
    """Signed distance to the midsurface f = 0 of a TPMS (periodic, unit cell): the surface is sampled on a
    grid of spacing h (points of the band |f|/|grad f| < h projected onto f = 0 by Newton steps, one per grid
    voxel), and s(x) = (x - p) . n with p the nearest sample and n its unit normal (error ~ h^2 / curvature
    radius, about 1e-4 cell for h = 0.006)."""

    def __init__(self, surface, offset=(0.0, 0.0, 0.0), h=0.006):
        from scipy.spatial import cKDTree
        self.F, self.off = core.SURFACES[surface], np.asarray(offset, float)
        g1 = (np.arange(int(np.ceil(1 / h))) + 0.5) * h
        P = []
        for gx in np.array_split(g1, 8):                           # chunks: memory
            x = np.array(np.meshgrid(gx, g1, g1, indexing="ij")).reshape(3, -1).T
            f, g = self._fg(x)
            x = x[np.abs(f) < h * np.linalg.norm(g, axis=1)]
            for _ in range(6):
                f, g = self._fg(x)
                x = x - (f / (g**2).sum(1))[:, None] * g
            P.append(x % 1.0)
        P = np.vstack(P)
        P = P[np.unique(np.floor(P / h).astype(int), axis=0, return_index=True)[1]]
        g = self._fg(P)[1]
        self.P, self.n = P, g / np.linalg.norm(g, axis=1)[:, None]
        self.tree = cKDTree(self.P, boxsize=1.0)

    def _fg(self, x, e=1e-6):
        """f and its gradient (per cell length) at unit-cell coordinates x (offset not applied)."""
        F = lambda y: self.F(*(2 * np.pi * y.T))
        return F(x), np.stack([(F(x + e * u) - F(x - e * u)) / (2 * e) for u in np.eye(3)], 1)

    def __call__(self, x):
        """(signed distance, unit normal) at positions x (cell units, specimen frame)."""
        y = (np.asarray(x) + self.off) % 1.0
        i = self.tree.query(y)[1]
        dy = y - self.P[i]
        dy -= np.round(dy)
        return (dy * self.n[i]).sum(1), self.n[i]

    def thickness(self, density, n=400000, seed=0):
        """Constant wall thickness t of the sheet |s| < t/2 with volume fraction `density`."""
        s = self(np.random.default_rng(seed).random((n, 3)))[0]
        return 2 * float(np.quantile(np.abs(s), density))


def shell_sites(box, N, ms, t, seed=0, phi0=0.66, shrink=0.99995, tol=0.005, maxit=60000, poly=0.0):
    """Random packing that follows a constant-thickness sheet (--packing shell): N particles start at random
    points of the sheet |s| < t/2 (ms: MidSurface) and are packed as in rcp_sites (overlaps of a shrinking
    diameter pushed apart, periodic box); after every step a centre with |s| > t/2 - d/2 is moved back along
    the wall normal, so the outer particles line the wall faces in smooth layers. Returns (positions,
    contact diameter); poly > 0 as in rcp_sites (each centre kept t/2 - d_i/2 from the midsurface)."""
    from scipy.spatial import cKDTree
    box = np.asarray(box, float)
    rng = np.random.default_rng(seed)
    x, nin, ntot = [], 0, 0
    while nin < N:                                  # starting points, rejection sampling of the sheet
        y = rng.random((200000, 3)) * box
        y = y[np.abs(ms(y)[0]) < t / 2]
        x.append(y); nin += len(y); ntot += 200000
    vol = nin / ntot * box.prod()                   # sheet volume
    x = np.vstack(x)[:N]
    fi = poly_factors(rng, N, poly)
    d = (6 * phi0 * vol / (np.pi * N)) ** (1 / 3)
    for _ in range(maxit):
        p = cKDTree(x, boxsize=box).query_pairs(d if fi is None else d * fi.max(), output_type="ndarray")
        ovmax = 0.0
        if len(p):
            dx = x[p[:, 0]] - x[p[:, 1]]
            dx -= box * np.round(dx / box)
            r = np.linalg.norm(dx, axis=1)
            ov = d - r if fi is None else np.maximum(d * (fi[p[:, 0]] + fi[p[:, 1]]) / 2 - r, 0)
            ovmax = ov.max()
            mv = (0.5 * ov / np.maximum(r, 1e-12))[:, None] * dx
            dl = np.zeros_like(x)
            np.add.at(dl, p[:, 0], mv)
            np.add.at(dl, p[:, 1], -mv)
            x = x + dl
        sd, nrm = ms(x)
        out = np.abs(sd) - (t / 2 - (d if fi is None else d * fi) / 2)
        w = out > 0
        x[w] -= (out[w] * np.sign(sd[w]))[:, None] * nrm[w]
        x %= box
        if ovmax < tol * d and (not w.any() or out.max() < tol * d):
            break
        d *= shrink
    return x, (d if fi is None else d * fi)


def nu_coefficients(nu):
    """(c, E factor) of the volumetric term for a target Poisson ratio (exact, affine)."""
    if abs(nu - 0.25) < 1e-12:
        return 0.0, 1.0
    if not 0.0 < nu < 0.48:
        raise ValueError(f"--nu {nu}: use 0 < nu < 0.48 (nu -> 0.5 makes the shear modulus vanish)")
    c = (3 - 12 * nu) / (2 * (1 + nu))
    return c, 6 * (1 + c) / (6 + c)


def build(surface="gyroid", phase="network", density=0.5, cells=(2, 2, 2), res=20, grip=0.6,
          break_strain=0.0, zeta=0.3, periodic=False, offset=(0.0, 0.0, 0.0), nu=0.25,
          yield_strain=0.0, hardening=0.0, yield_scatter=0.5, yield_subtypes=5, voxels=None, defects=None,
          break_tension_only=False, density_scatter=0.0, scatter_length=0.5, scatter_seed=0,
          break_triax=None, packing="fcc", packing_seed=0, wall="level", poly=0.0):
    """Particles, bonds and grips of one specimen. Returns a dict (see write()).
    voxels: dict(img=[x, y, z] array, voxel_size=cell units, threshold=None|value, path=str) takes
    the solid from an image (a µCT scan) instead of the TPMS equation; `cells` is then ignored and
    the specimen is the image's extent. defects: dict of meso_geometry options (thickness,
    roughness, corr, porosity, pore_radius, pore_sd, powder, powder_radius, powder_sd, seed; lengths
    in cell units), applied to every geometry except a fully solid one."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if hardening > 0 and yield_strain <= 0:
        raise ValueError("--hardening needs a yield strain or yield stress")
    import meso_geometry as mg
    a = 1.0 / res                                   # FCC cubic cell (cell edge = 1)
    vinfo = sinfo = None
    nu_t = nu                                       # target; nu below is what the affine relations get
    ms = twall = None
    if packing == "shell":
        wall = "constant"
    if wall == "constant":                          # sheet of constant thickness about the midsurface
        if voxels is not None or surface not in core.SURFACES or phase != "sheet" or density_scatter > 0:
            raise ValueError("--wall constant and --packing shell need a TPMS sheet (no --voxels, "
                             "no --density-scatter)")
        ms = MidSurface(surface, offset)
        twall = ms.thickness(density)
    elif wall != "level":
        raise ValueError(f"--wall {wall}: level or constant")
    if packing in ("rcp", "shell"):
        kfit, nufit = rcp_fits(poly)
        nu = 0.25 + (nu - 0.25) / nufit
        yield_strain *= RCP_YIELD_FIT
    if voxels is not None:
        if periodic:
            raise ValueError("a scanned specimen is not periodic: drop --periodic")
        cells = np.array(voxels["img"].shape) * voxels["voxel_size"]   # extent, cell units
        surface, ph, level = "voxels", "scan", None
    else:
        cells = np.array(cells, int)
    if packing == "rcp":                            # random close packing, same number density as FCC
        box = cells.astype(float)
        pos, dc = rcp_sites(box, 4 / a**3, packing_seed, poly=poly)
        pf = rcp_pairs(cKDTree(pos, boxsize=box), pos, dc, box)
        dfx = pos[pf[:, 0]] - pos[pf[:, 1]]
        dfx -= box * np.round(dfx / box)
        kunit = 15 * box.prod() / np.sum(dfx**2) * kfit        # bond k per unit shear modulus
    elif packing == "shell":                        # random packing that follows the sheet walls
        box = cells.astype(float)
        pos, dc = shell_sites(box, int(round(4 / a**3 * density * box.prod())), ms, twall, packing_seed,
                              poly=poly)
        pb, db = rcp_sites(np.ones(3), 4 / a**3, packing_seed, poly=poly)  # bulk RCP: bond stiffness
        pf = rcp_pairs(cKDTree(pb, boxsize=1.0), pb, db, np.ones(3))
        dfx = pb[pf[:, 0]] - pb[pf[:, 1]]
        dfx -= np.round(dfx)
        kunit = 15 / np.sum(dfx**2) * kfit
    elif packing == "fcc":
        if poly > 0:
            raise ValueError("--poly needs --packing rcp or shell")
        pos = fcc_sites(np.ceil(cells * res - 1e-9).astype(int)) * a + a / 4   # off the faces
        pos = pos[np.all(pos < cells, axis=1)]
        dc = a / np.sqrt(2)
    else:
        raise ValueError(f"--packing {packing}: fcc, rcp or shell")
    diam = None
    if np.ndim(dc):                                 # polydisperse: per-particle diameters, mean as "contact"
        diam, dc = dc, float(dc.mean())
    if voxels is not None:
        keep, thr = mg.voxel_solid(voxels["img"], pos, voxels["voxel_size"], voxels.get("threshold"))
        vinfo = dict(path=voxels.get("path"), shape=list(voxels["img"].shape),
                     voxel_size=float(voxels["voxel_size"]), threshold=float(thr))
    elif surface == "solid":
        keep = np.ones(len(pos), bool); level = None; ph = "solid"
    elif ms is not None:                            # constant wall: |s| < t/2 (shell packing: all inside)
        if packing == "shell":
            keep = np.ones(len(pos), bool)
        else:                                       # t from the sites, so the site count gives the density
            sa = np.abs(ms(pos)[0])
            twall = 2 * float(np.quantile(sa, density))
            keep = sa <= twall / 2
        level, ph = None, phase
    else:
        f = core.SURFACES[surface](*(2 * np.pi * (pos + np.asarray(offset, float)).T))
        ph = phase
        level = core.level_for_density(f, ph, density)
        keep = core.solid_mask(f, ph, level)
        if density_scatter > 0:
            keep, sinfo = scatter_mask(f, ph, pos, cells, density, density_scatter, scatter_length,
                                       scatter_seed, periodic)
    dinfo = None
    if defects and ph != "solid":
        dfx = dict(defects)
        seed, box = int(dfx.get("seed", 0)), (cells.astype(float) if periodic else None)
        n0 = int(keep.sum())
        keep = mg.surface_defects(pos, keep, a, cells, dfx.get("thickness", 0.0), dfx.get("roughness", 0.0),
                                  dfx.get("corr", 0.05), seed=seed, box=box)
        n1 = int(keep.sum())
        keep, npores = mg.add_pores(pos, keep, a, dfx.get("porosity", 0.0), dfx.get("pore_radius", 0.0),
                                    dfx.get("pore_sd", 0.0), seed=seed + 1, box=box)
        n2 = int(keep.sum())
        keep, npowder = mg.add_powder(pos, keep, a, dfx.get("powder", 0.0), dfx.get("powder_radius", 0.0),
                                      dfx.get("powder_sd", 0.0), seed=seed + 2, box=box)
        dinfo = dict(dfx, sites_design=n0, sites_after_surface=n1, sites_after_pores=n2,
                     sites_final=int(keep.sum()), pores=npores, powder_particles=npowder,
                     porosity_achieved=1 - n2 / n1 if dfx.get("porosity") else 0.0,
                     powder_achieved=keep.sum() / n2 - 1 if dfx.get("powder") else 0.0)
    pos = pos[keep]
    if diam is not None:
        diam = diam[keep]
    t = cKDTree(pos, boxsize=cells.astype(float) if periodic else None)
    if packing in ("rcp", "shell"):                 # bond types: RCP_BINS classes of rest length
        pp = rcp_pairs(t, pos, dc if diam is None else diam, cells.astype(float) if periodic else None)
        d = pos[pp[:, 0]] - pos[pp[:, 1]]
        if periodic:
            d -= cells * np.round(d / cells)
        r0 = np.linalg.norm(d, axis=1)
        edges = np.quantile(r0, np.linspace(0, 1, RCP_BINS + 1))
        cls = np.clip(np.searchsorted(edges, r0, side="right") - 1, 0, RCP_BINS - 1)
        shells = [pp[cls == j] for j in range(RCP_BINS)]
        r0s = [float(r0[cls == j].mean()) for j in range(RCP_BINS)]
        kunits = [kunit] * RCP_BINS
        names = [f"bonds {edges[j] / dc:.3f}-{edges[j + 1] / dc:.3f} d" for j in range(RCP_BINS)]
    else:
        p1 = t.query_pairs(a * 0.85, output_type="ndarray")         # first neighbours (a/sqrt2)
        p12 = t.query_pairs(a * 1.05, output_type="ndarray")
        d = pos[p12[:, 0]] - pos[p12[:, 1]]
        if periodic:
            d -= cells * np.round(d / cells)
        p2 = p12[np.linalg.norm(d, axis=1) > a * 0.85]              # second neighbours (a)
        shells, r0s, kunits = [p1, p2], [a / np.sqrt(2), a], [a, a / 4]
        names = ["first neighbours", "second neighbours"]
    # keep the largest connected piece (floating bits carry no load)
    allp = np.vstack(shells)
    g = coo_matrix((np.ones(len(allp)), (allp[:, 0], allp[:, 1])), shape=(len(pos),) * 2)
    nc, lab = connected_components(g, directed=False)
    big = lab == np.argmax(np.bincount(lab))
    newid = -np.ones(len(pos), int); newid[big] = np.arange(big.sum())
    pos = pos[big]
    shells = [newid[sh[big[sh[:, 0]] & big[sh[:, 1]]]] for sh in shells]
    # bonds of each particle per shell; the time step follows the stiffest particle
    zcnt = np.array([np.bincount(sh.ravel(), minlength=len(pos)) for sh in shells])
    types = np.ones(len(pos), int)
    if not periodic:
        z = pos[:, 2]
        types[z < z.min() + grip * a] = 2
        types[z > z.max() - grip * a] = 3
        if not ((types == 2).any() and (types == 3).any()):
            raise ValueError(f"{surface} {ph}: the solid does not reach both platens")
    # spring constants (per displacement) for E_s = 1: a shear modulus mu needs k = mu x kunit per shell
    # (FCC: k1 = mu a, k2 = k1 / 4, so E = 2.5 k1 / a), rescaled by the volumetric term's E factor when
    # nu != 0.25; the volumetric coefficient of a shell is a_v = c k r0
    m = a**3 / 4                                                   # rho_s = 1 (FCC number density)
    # polydisperse packings: a_v = c k x each bond's own r0 (bpm/spring volume/r0, patch item 7); with c near
    # -1 (non-yielding network) a type-mean r0 gives the shortest bonds of a wide r0 class negative stiffness
    vr0 = poly > 0
    rv = [1.0] * len(r0s) if vr0 else r0s
    overlay, G_o = None, 0.0
    if yield_strain > 0:                    # plastic springs + non-yielding (volumetric) springs
        G_o = hardening_shear(hardening, nu)
        G_p, ko, c_o = plastic_split(nu, G_o)
        k = [G_p * u for u in kunits]
        av, c_vol = None, 0.0
        if ko > 1e-12:
            kov = [ko * u for u in kunits]
            overlay = dict(k=kov, c=c_o, G_o=G_o,
                           av=[c_o * kk * r for kk, r in zip(kov, rv)] if abs(c_o) > 1e-9 else None)
        w2 = (G_p + ko * (1 + abs(c_o))) * (zcnt * np.array(kunits)[:, None]).sum(0).max() / m
    else:
        c_vol, e_vol = nu_coefficients(nu)
        k = [0.4 / e_vol * u for u in kunits]
        av = [c_vol * kk * r for kk, r in zip(k, rv)] if c_vol else None
        w2 = (zcnt * np.array(k)[:, None]).sum(0).max() * (1 + abs(c_vol)) / m
    gam = [zeta * 2 * np.sqrt(kk * m / 2) for kk in k]
    w = np.sqrt(w2)
    return dict(pos=pos, types=types, bonds=shells, a=a, m=m, k=k, gamma=gam, r0=r0s, shell_names=names,
                packing=packing, packing_seed=packing_seed if packing != "fcc" else None, contact=dc,
                wall=wall, wall_thickness=twall, poly=poly, volume_r0=vr0,
                av=av, nu=nu_t, nu_affine=nu, yield_strain=yield_strain, hardening=hardening, overlay=overlay,
                yield_scatter=yield_scatter, yield_subtypes=yield_subtypes if yield_scatter > 0 else 1,
                ecrit=break_strain if break_strain > 0 else 1e6, dt=0.1 / w, cells=cells.tolist(),
                break_tension_only=bool(break_tension_only and break_strain > 0),
                break_triax=list(map(float, break_triax)) if break_triax and break_strain > 0 else None,
                periodic=periodic, offset=list(map(float, offset)),
                surface=surface, phase=ph, level=level, density_target=density,
                density=len(pos) * m / np.prod(cells), removed=int((~big).sum()), res=res,
                grips=(int((types == 2).sum()), int((types == 3).sum())), voxels=vinfo, defects=dinfo,
                density_scatter=sinfo)


def scatter_mask(f, phase, pos, cells, density, sd, length, seed=0, periodic=False):
    """Solid mask with a smoothly varying local density rho0 (1 + sd h(x)): h is a Gaussian random field
    (unit rms, Gaussian kernel sigma = length, cell units; periodic for a periodic box), and each site is
    thresholded at the TPMS level of its local density. A global shift keeps the mean density at rho0.
    Unlike --roughness (a lattice distance estimate, all-or-nothing below one site spacing), this works
    for wall-thickness changes much smaller than the site spacing. Returns (mask, info with the
    per-cell densities)."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    g = np.sort(np.abs(f) if phase == "sheet" else f)
    ext = np.asarray(cells, float)
    n = np.maximum(4, np.round(ext / min(length / 3, 0.1)).astype(int))    # grid spacing ext / n
    sp = ext / n
    rng = np.random.default_rng(seed)
    if periodic:                    # grid points at 0 .. (n-1) sp, period exactly ext
        grid = gaussian_filter(rng.standard_normal(n), length / sp, mode="wrap")
        h = map_coordinates(grid, (pos / sp).T, order=1, mode="grid-wrap")
    else:
        grid = gaussian_filter(rng.standard_normal(n + 1), length / sp, mode="reflect")
        h = map_coordinates(grid, (pos / sp).T, order=1, mode="nearest")
    h = (h - h.mean()) / (h.std() or 1.0)                           # unit rms, zero mean over the sites
    q = lambda rho: g[np.clip(np.round(np.clip(rho, 0, 1) * (len(g) - 1)).astype(int), 0, len(g) - 1)]
    val = np.abs(f) if phase == "sheet" else f
    target = int(round(density * len(f)))
    lo, hi = -0.5, 0.5                                             # shift of the local density
    for _ in range(60):
        c = 0.5 * (lo + hi)
        n = int((val <= q(density * (1 + sd * h) + c)).sum())
        lo, hi = (c, hi) if n < target else (lo, c)
    keep = val <= q(density * (1 + sd * h) + 0.5 * (lo + hi))
    ci = np.floor(pos[keep]).astype(int)
    nc = np.asarray(np.ceil(cells - 1e-9), int)
    per = np.bincount(np.ravel_multi_index(ci.T, nc, mode="clip"), minlength=int(np.prod(nc)))
    alls = np.bincount(np.ravel_multi_index(np.floor(pos).astype(int).T, nc, mode="clip"), minlength=int(np.prod(nc)))
    rho_cell = per / np.maximum(alls, 1)
    info = dict(sd=sd, length=length, seed=seed, cell_density_mean=float(rho_cell.mean()),
                cell_density_sd=float(rho_cell.std()), cell_density_min=float(rho_cell.min()),
                cell_density_max=float(rho_cell.max()))
    return keep, info


def yield_strain_for(sigma_y, nu=0.25, hardening=0.0):
    """Bond yield strain giving a 0.2 %-offset yield stress sigma_y (units of E_s) of the solid
    (YIELD_FIT, for --yield-scatter 0.5)."""
    G_o = hardening_shear(hardening, nu)
    G_p = plastic_split(nu, G_o)[0]
    return (sigma_y - 0.049 * G_o) / (_fit_at(YIELD_FIT, nu) * G_p)


def physical(E_s=None, rho_s=None, cell=None):
    """Unit conversion for E_s [GPa], rho_s [g/cm3], cell edge [m]; None if incomplete."""
    if not (E_s and rho_s and cell):
        return None
    c = np.sqrt(E_s * 1e9 / (rho_s * 1e3))                         # bar wave speed, m/s
    return dict(E_s_GPa=E_s, rho_s_gcc=rho_s, cell_m=cell, wave_speed_m_s=c, tau_s=cell / c)


def write(s, out, erate=1e-3, strain=0.05, dump_every=0.01, units=None, out_every=0.001, tension=False,
          checkpoint=0.0, rebuild=False, friction=0.0, relax=0.0, fatigue=None):
    """Writes tpms.data, in.compress (in.resume with checkpoint) and meso.json. friction > 0: frictional
    contacts between unbonded particles (pair granular; needs rebuild and LAMMPS with GRANULAR).
    relax > 0: a relaxation stage of this length (tau) before loading: damped dynamics (fix viscous, damping
    time relax/10) at zero strain, the periodic box held at zero stress on all three axes, so the residual
    forces of the as-built packing fade (the spring model's geometry optimisation; it is athermal, there is
    no temperature to equilibrate). Velocities are then zeroed and the loading starts from the relaxed box.
    fatigue: dict(smax, r, cycles, max_strain, dump, damage) writes in.fatigue (stress-controlled cycling,
    meso_fatigue.py) instead of in.compress; smax in units of E_s; damage = None or [mode, values...] of
    the bond keyword fatigue/damage (patched LAMMPS)."""
    if friction < 0:
        raise ValueError("--friction must be >= 0")
    if friction > 0 and not rebuild:
        raise ValueError("--friction needs --rebuild: contacts form as walls break and meet")
    os.makedirs(out, exist_ok=True)
    pos, types, shells = s["pos"], s["types"], s["bonds"]
    names = s.get("shell_names") or ["first neighbours", "second neighbours"]
    dcon = s.get("contact") or s["a"] / np.sqrt(2)
    if s["periodic"]:
        lo, hi = np.zeros(3), np.array(s["cells"], float)
    else:
        pad = 2 * s["a"]
        lo, hi = pos.min(0) - pad, pos.max(0) + pad
    k1, g1, dt = s["k"][0], s["gamma"][0], s["dt"]
    nsteps = int(round(strain / (erate * dt)))
    nout = max(10, int(round(out_every / (erate * dt))))
    ndump = max(nout, 100 * int(round(dump_every / (erate * dt) / 100)))
    plastic = s["yield_strain"] > 0
    style = "bpm/spring/plastic" if plastic else "bpm/spring"
    dkw = ""
    if fatigue:
        import meso_fatigue
        if not s["periodic"] or tension:
            raise ValueError("--fatigue needs --periodic (compression-compression cycling of the cell)")
        if checkpoint > 0:
            raise ValueError("--fatigue does not support --checkpoint")
        if fatigue.get("damage"):
            if not plastic:
                raise ValueError("--fatigue-damage needs plastic bonds (--yield-stress or --yield-strain)")
            if not rebuild:
                raise ValueError("--fatigue-damage needs --rebuild (patched LAMMPS)")
            dkw = meso_fatigue.damage_keyword(fatigue["damage"])
    # fatigue/damage removes bonds at D = 1, so bonds must be breakable (no break strain: ecrit 1, never met)
    kw = " break no smooth no" if s["ecrit"] > 1e5 and not dkw else (" smooth no" if s["ecrit"] > 1e5 else "")
    if s.get("break_tension_only"):             # patched LAMMPS: compressed bonds neither break nor soften
        kw += " break/compression no"
    if s.get("break_triax"):                    # patched LAMMPS: stress-state dependent break strain
        if not (s["av"] or (s.get("overlay") and s["overlay"]["av"])):
            raise ValueError("--break-triax needs the volume term (--nu other than 0.25)")
        kw += " break/triax {:g} {:g}".format(*s["break_triax"])
    ec = min(s["ecrit"], 1.0)
    ov = s.get("overlay")
    # bond types: (pairs, style, coefficients, comment)
    table = []
    nsub = s.get("yield_subtypes", 1) if plastic else 1
    rng = np.random.default_rng(12345)
    for shell, (bb, k, g) in enumerate(zip(shells, s["k"], s["gamma"])):
        name = names[shell]
        if plastic:
            f_y = np.linspace(1 - s.get("yield_scatter", 0.0), 1 + s.get("yield_scatter", 0.0), nsub)
            sub = rng.integers(0, nsub, len(bb)) if nsub > 1 else np.zeros(len(bb), int)
            for j in range(nsub):
                table.append((bb[sub == j], style, f"{k:.8g} {ec:g} {g:.8g} "
                              f"{s['yield_strain'] * f_y[j]:.6g}", f"{name}, yield x {f_y[j]:.3g}"))
        else:
            av = f" {s['av'][shell]:.8g}" if s["av"] else ""
            table.append((bb, style, f"{k:.8g} {ec:g} {g:.8g}{av}", name))
    if ov:                          # parallel non-yielding springs: bulk modulus and hardening
        for shell, bb in enumerate(shells):
            av = f" {ov['av'][shell]:.8g}" if ov["av"] else ""
            table.append((bb, "bpm/spring", f"{ov['k'][shell]:.8g} {ec:g} 0.0{av}",
                          f"{names[shell]}, non-yielding"))
    styles = list(dict.fromkeys(t[1] for t in table))
    vkw = " volume/factor yes" if s["av"] or (ov and ov["av"]) else ""
    if vkw and s.get("volume_r0"):
        vkw += " volume/r0 yes"                 # a_v per unit rest length (patched LAMMPS, item 7)
    if len(styles) > 1:
        bstyle = "hybrid " + " ".join(st + kw + (vkw if st == "bpm/spring" else "")
                                      + (dkw if st == "bpm/spring/plastic" else "") for st in styles)
        coeffs = "\n".join(f"bond_coeff      {i + 1} {st} {c}       # {cm}" for i, (_, st, c, cm) in enumerate(table))
    else:
        bstyle = styles[0] + kw + vkw + dkw
        coeffs = "\n".join(f"bond_coeff      {i + 1} {c}       # {cm}" for i, (_, st, c, cm) in enumerate(table))
    with open(os.path.join(out, "tpms.data"), "w") as f:
        f.write(f"mesoscale TPMS {s['surface']} {s['phase']} rho={s['density']:.4f} "
                f"cells={s['cells']} res={s['res']}{' periodic' if s['periodic'] else ''}\n\n")
        nb = sum(len(t[0]) for t in table)
        f.write(f"{len(pos)} atoms\n{nb} bonds\n3 atom types\n{len(table)} bond types\n"
                f"30 extra bond per atom\n60 extra special per atom\n\n")
        for k, ax in enumerate("xyz"):
            f.write(f"{lo[k]:.6f} {hi[k]:.6f} {ax}lo {ax}hi\n")
        if friction > 0:            # spheres of diameter = first-neighbour distance, same mass per particle
            dia = dcon
            rho_p = s["m"] / (np.pi / 6 * dia**3)
            f.write("\nAtoms # bpm/sphere\n\n")
            f.writelines(f"{i+1} 1 {t} {dia:.12g} {rho_p:.12g} {x:.6f} {y:.6f} {z:.6f}\n" for i, (t, (x, y, z)) in
                         enumerate(zip(types, pos)))
        else:
            f.write("\nMasses\n\n" + "".join(f"{t} {s['m']:.8g}\n" for t in (1, 2, 3)))
            f.write("\nAtoms # bond\n\n")
            f.writelines(f"{i+1} 1 {t} {x:.6f} {y:.6f} {z:.6f}\n" for i, (t, (x, y, z)) in
                         enumerate(zip(types, pos)))
        f.write("\nBonds\n\n")
        k = 0
        for bt, (bb, *_) in enumerate(table, 1):
            f.writelines(f"{k + j + 1} {bt} {i + 1} {l + 1}\n" for j, (i, l) in enumerate(bb))
            k += len(bb)
    # LAMMPS (22 Jul 2025 .. 30 Sep 2026) BPM bond history (fix BOND_HISTORY) scrambles the stored rest
    # lengths at the first neighbour-list rebuild when BPM bond styles are hybridised (the stress halves):
    # on the first compute the history is indexed by the hybrid sub-list, later by the full bond list.
    # Unpatched, the lists are built once and never rebuilt; rebuild=True (--rebuild) needs LAMMPS with
    # patches/lammps-bpm-hybrid-history.patch (which also fixes two bond-breaking bugs that appear with
    # rebuilds), and is what allows restarts (--checkpoint), MPI and new contacts.
    neigh = ("neigh_modify    once yes        # no rebuilds: BPM bond history + bond_style hybrid "
             "(see meso_tpms.py)" if len(styles) > 1 and not rebuild
             else "neigh_modify    every 1 delay 0 check yes")
    u = units or {}
    unit_note = (f"# Physical units: E_s = {u['E_s_GPa']:g} GPa, rho_s = {u['rho_s_gcc']:g} g/cm3, "
                 f"cell = {u['cell_m']:g} m -> stress x {u['E_s_GPa']:g} GPa, tau = {u['tau_s']:.4g} s,\n"
                 f"#   erate {erate:g}/tau = {erate / u['tau_s']:.4g} 1/s\n") if u else ""
    if friction > 0:    # same normal spring k1 (d - r) and damping as pair bpm/spring; tangential spring k1/2
        pair = (f"pair_style      granular                               # contacts between unbonded particles\n"
                f"pair_coeff      * * hooke {k1:.8g} {g1:.8g} tangential linear_history {0.5 * k1:.8g} 1.0 "
                f"{friction:g} damping velocity    # Coulomb friction {friction:g}")
    else:
        pair = (f"pair_style      bpm/spring\n"
                f"pair_coeff      * * {k1:.8g} {dcon:.8g} {g1:.8g}    # repulsion between unbonded particles")
    material = (f"isotropic, E = 1, Poisson ratio {s['nu']:g}"
                + (f", bond yield strain {s['yield_strain']:g}" if plastic else "")
                + (f" (+-{100 * s.get('yield_scatter', 0):.0f} % spread over {nsub} bond types)" if nsub > 1 else "")
                + (f", hardening {s['hardening']:g}" if s.get('hardening') else "")
                + (f"; non-yielding springs: shear G_o = {ov['G_o']:.4g}, volumetric c = {ov['c']:.4g}" if ov else ""))
    head = f"""# Mesoscale compression of a TPMS {'lattice (periodic)' if s['periodic'] else 'block'} (meso_tpms.py): {s['surface']} {s['phase']},
# relative density {s['density']:.4f}, {s['cells']} cells, {s.get('packing', 'fcc').upper()} res {s['res']} per cell.
# Normalised units: cell edge = 1, E_s = 1, rho_s = 1 (stress in units of E_s, time in
# tau = L_cell / sqrt(E_s/rho_s)). Bonded material: {material}.
{unit_note}#   lmp -in in.compress                       (override: -var erate 2.5e-4 -var strain 0.1)
variable        erate  index {erate:g}        # dimensionless strain rate (per tau)
variable        strain index {strain:g}
units           lj
dimension       3
boundary        {'p p p' if s['periodic'] else 's s s'}
atom_style      {'bpm/sphere' if friction > 0 else 'bond'}
newton          on off
comm_modify     vel yes cutoff {3 * s['a']:.6g}
special_bonds   lj 0.0 1.0 1.0 coul 1.0 1.0 1.0
read_data       tpms.data
bond_style      {bstyle}
{coeffs}
{pair}
neighbor        {0.3 * s['a']:.6g} bin
{neigh}
timestep        {dt:.6g}
compute         nb all nbond/atom
compute         nbt all reduce sum c_nb
variable        bonds equal c_nbt/2
"""
    if tension and not s["periodic"]:
        raise ValueError("--tension needs --periodic")
    integ = "nve/sphere" if friction > 0 else "nve"
    if checkpoint > 0 and not rebuild:
        raise ValueError("--checkpoint needs --rebuild (patched LAMMPS): restart files lose the BPM bond "
                         "history of runs without neighbour-list rebuilds")
    rlx = ""
    if relax > 0:
        nrel = max(100, int(round(relax / dt)))
        rcheck = ('print           "variable lx0 equal $(lx)" file relax.vars screen no\n'
                  'print           "variable ly0 equal $(ly)" append relax.vars screen no\n'
                  'print           "variable lz0 equal $(lz)" append relax.vars screen no\n'
                  if checkpoint > 0 and s["periodic"] else "")
        rbar = (f"fix             rbar all press/berendsen aniso 0.0 0.0 2.0 modulus {0.5 * s['density']**2:.4g} "
                f"dilate all\n" if s["periodic"] else "")
        rlx = f"""
# ---- relaxation ({relax:g} tau): damped dynamics at zero strain{', box at zero stress (x, y, z)' if s['periodic'] else ', free'};
#      the residual forces of the as-built packing fade before loading ----
compute         rp all pressure NULL virial
compute         rke all ke
fix             rint all {integ}
fix             rvis all viscous {s['m'] * 10 / relax:.6g}      # damping time {relax / 10:g} tau
{rbar}{'fix             rmom all momentum 100 linear 1 1 1' + chr(10) if s['periodic'] else ''}thermo_style    custom step c_rp[1] c_rp[2] c_rp[3] c_rke lx ly lz
thermo          {max(1, nrel // 20)}
run             {nrel}
{'unfix           rbar' + chr(10) if s['periodic'] else ''}{'unfix           rmom' + chr(10) if s['periodic'] else ''}unfix           rvis
unfix           rint
velocity        all set 0.0 0.0 0.0
print           "relaxed: stress xx yy zz $(c_rp[1]:%.3g) $(c_rp[2]:%.3g) $(c_rp[3]:%.3g) (E_s), box $(lx:%.6g) $(ly:%.6g) $(lz:%.6g)"
{rcheck}reset_timestep  0
uncompute       rp
uncompute       rke
"""
    if s["periodic"] and tension:
        body = f"""
# ---- infinite lattice: STRETCH z (fix deform), x and y at zero stress (Berendsen) ----
compute         pv all pressure NULL virial                    # homogenised stress of the cell
variable        lz0 equal $(lz)
variable        lx0 equal $(lx)
variable        ly0 equal $(ly)
variable        strn  equal (lz-v_lz0)/v_lz0
variable        stress equal -c_pv[3]                          # sigma_zz: tension positive, units of E_s
variable        lat   equal 0.5*(lx/v_lx0+ly/v_ly0)-1.0
fix             int all {integ}
fix             mom all momentum 100 linear 1 1 1             # no drift of the whole lattice
fix             def all deform 1 z erate ${{erate}} remap x
fix             bar all press/berendsen x 0.0 0.0 2.0 y 0.0 0.0 2.0 couple none modulus {0.5 * s['density']**2:.4g} dilate all
compute         ke all ke
"""
    elif s["periodic"]:
        body = f"""
# ---- infinite lattice: compress z (fix deform), x and y at zero stress (Berendsen) ----
compute         pv all pressure NULL virial                    # homogenised stress of the cell
variable        lz0 equal $(lz)
variable        lx0 equal $(lx)
variable        ly0 equal $(ly)
variable        strn  equal (v_lz0-lz)/v_lz0
variable        stress equal c_pv[3]                           # -sigma_zz: compression positive, units of E_s
variable        lat   equal 0.5*(lx/v_lx0+ly/v_ly0)-1.0
fix             int all {integ}
fix             mom all momentum 100 linear 1 1 1             # no drift of the whole lattice
fix             def all deform 1 z erate -${{erate}} remap x
fix             bar all press/berendsen x 0.0 0.0 2.0 y 0.0 0.0 2.0 couple none modulus {0.5 * s['density']**2:.4g} dilate all
compute         ke all ke
"""
    else:
        # start-up values that in.resume must not recompute from the deformed state
        ckvars = ("".join(f'print           "variable {v} equal ${{{v}}}" {"file" if k == 0 else "append"} resume.vars '
                          'screen no\n' for k, v in enumerate(("Lg", "zM1", "zM2", "rxy0", "d0f")))
                  if checkpoint > 0 else "")
        body = f"""
# ---- block: bottom grip fixed, top grip moves down, sides free ----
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
fix             int mobile {integ}
velocity        mobile ramp vz 0.0 -${{vpush}} z ${{zB}} ${{zT}} sum yes     # no start-up shock

variable        d0    equal xcm(gripT,z)-xcm(gripB,z)
variable        d0f   equal ${{d0}}
{ckvars}variable        strn  equal (v_d0f-(xcm(gripT,z)-xcm(gripB,z)))/v_Lg
compute         fT gripT reduce sum fz
compute         fB gripB reduce sum fz
variable        force equal 0.5*(c_fT-c_fB)
variable        stress equal v_force/v_A0                              # compression positive, units of E_s
variable        lat   equal v_rxy/v_rxy0-1.0
compute         ke mobile ke
"""
    tail = f"""variable        nsteps equal round(${{strain}}/(${{erate}}*dt))
fix             ss all ave/time 1 1 {nout} v_strn v_stress v_lat v_bonds c_ke &
                file stress_strain.txt title2 "# step strain stress(E_s) lateral_strain bonds ke"
thermo_style    custom step v_strn v_stress v_lat v_bonds c_ke
thermo          {ndump}
dump            d1 all custom {ndump} tpms.dump id type x y z c_nb
dump_modify     d1 sort id
run             ${{nsteps}}
"""
    if fatigue:
        body = body.replace("fix             def all deform 1 z erate -${erate} remap x\n", "")
        sig_note = (f" = {fatigue['smax'] * 1000 * u['E_s_GPa']:.4g} MPa" if u else "")
        tail = meso_fatigue.loop_input(fatigue["smax"], fatigue["r"], fatigue["cycles"], fatigue["max_strain"],
                                       erate, nout, ndump, fatigue.get("dump", "peak"), bool(dkw), sig_note)
        head = head.replace("#   lmp -in in.compress                       (override: -var erate 2.5e-4 -var strain 0.1)",
                            "#   lmp -in in.fatigue                        (stress-controlled cycling, meso_fatigue.py)")
    if checkpoint > 0:
        nck = max(nout, nout * int(round(checkpoint / (erate * dt) / nout)))
        tail = tail.replace("run             ${nsteps}\n",
                            f"restart         {nck} restart.*      # checkpoints: continue with lmp -in in.resume\n"
                            "run             ${nsteps}\n")
    with open(os.path.join(out, "in.fatigue" if fatigue else "in.compress"), "w") as f:
        f.write(head + rlx + body + tail)
    if checkpoint > 0:
        with open(os.path.join(out, "in.resume"), "w") as f:
            f.write(resume_input(head + body + tail, s["cells"], tension, s["periodic"], relaxed=relax > 0))
    meta = {k: v for k, v in s.items() if k not in ("pos", "types", "bonds")}
    meta.update(n_particles=len(pos), n_bonds=sum(len(b) for b in shells), erate=erate, strain=strain,
                steps=nsteps, quasi_static_number=erate * float(np.ptp(pos[:, 2])), units=units)
    if units:
        meta["erate_per_s"] = erate / units["tau_s"]
    if tension:
        meta["tension"] = True
    if checkpoint > 0:
        meta["checkpoint_steps"] = nck
    if rebuild:
        meta["rebuild"] = True
    if friction > 0:
        meta["friction"] = friction
    if relax > 0:
        meta["relax"] = relax
    if fatigue:
        meta["fatigue"] = dict(fatigue, damage=list(fatigue.get("damage") or []) or None)
    with open(os.path.join(out, "meso.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return meta


def resume_input(txt, cells, tension, periodic=True, relaxed=False):
    """in.resume: continue a run from its newest checkpoint (restart.<step>). Bonds, their stored rest
    lengths (BPM bond history), velocities, groups and styles come from the restart file; bond coefficients
    are given again (restart files miss those of bpm/spring under bond_style hybrid); output is appended
    and checkpoints keep being written (restart line of in.compress kept).
    Periodic: the original box is written in (relaxed: read from relax.vars, the box after --relax), and fix
    deform keeps the original engineering strain rate.
    Finite block: the grip gap, band and reference values come from resume.vars, written by in.compress;
    the top grip keeps moving at its original speed."""
    keep, skip = [], ("units", "dimension", "boundary", "atom_style", "special_bonds", "bond_style",
                      "pair_style", "pair_coeff", "timestep")
    once = ("zB", "zT", "Lg", "H", "zM1", "zM2", "rxy0", "d0", "d0f")      # finite block: from resume.vars
    for line in txt.splitlines():
        w = line.split()
        # groups (the mid-height band included) come with the restart file, as defined at the start
        if not periodic and w and (w[0] in ("print", "velocity", "region", "group") or w[:3] == ["run", "0", "post"]
                                   or (w[0] == "variable" and len(w) > 1 and w[1] in once)):
            continue
        if not periodic and w[:2] == ["variable", "A0"]:
            keep.append(line)
            keep.append("include         resume.vars                            # start-up values of in.compress")
            continue
        if w and w[0] == "read_data":
            line = "read_restart    restart.*                              # newest checkpoint"
        elif w and w[0] in skip:
            continue
        elif relaxed and line.startswith("variable        lz0 equal"):
            line = "include         relax.vars                             # box after the relaxation"
        elif relaxed and line.startswith(("variable        lx0 equal", "variable        ly0 equal")):
            continue
        elif line.startswith("variable        lz0 equal"):
            line = f"variable        lz0 equal {cells[2]:g}                          # original box"
        elif line.startswith("variable        lx0 equal"):
            line = f"variable        lx0 equal {cells[0]:g}"
        elif line.startswith("variable        ly0 equal"):
            line = f"variable        ly0 equal {cells[1]:g}"
        elif line.startswith("fix             def all deform"):
            # erate is relative to the box when the fix is defined: rescale to keep the original rate
            sign = "" if tension else "-"
            line = (f"fix             def all deform 1 z erate {sign}$(v_erate*v_lz0/lz) remap x"
                    "   # same engineering rate")
        elif "file stress_strain.txt" in line:
            line = line.replace("file stress_strain.txt", "append stress_strain.txt")
        elif line.startswith("dump_modify     d1"):
            line += " append yes"
        elif line.startswith("run             ${nsteps}"):
            line = "run             ${nsteps} upto"
        keep.append(line)
    return "\n".join(keep).replace("# Mesoscale", "# RESUME of a mesoscale", 1) + "\n"


def trim_outputs(d, step):
    """Drop what an interrupted run wrote at or after timestep `step` (the checkpoint it resumes from):
    rows of stress_strain.txt and frames of tpms.dump, which in.resume appends to again."""
    p = os.path.join(d, "stress_strain.txt")
    if os.path.exists(p):
        with open(p) as f:
            lines = [l for l in f if l.startswith("#") or not l.split() or int(float(l.split()[0])) < step]
        with open(p, "w") as f:
            f.writelines(lines)
    p = os.path.join(d, "tpms.dump")
    if os.path.exists(p):
        out, keep, frame = [], True, []
        with open(p) as f:
            for l in f:
                if l.startswith("ITEM: TIMESTEP"):
                    if keep:
                        out += frame
                    frame, keep = [l], None
                    continue
                if keep is None:
                    keep = int(l) < step
                frame.append(l)
        if keep:
            out += frame
        with open(p, "w") as f:
            f.writelines(out)


def resume(d, lmp="lmp", dry_run=False):
    """Continue the --checkpoint run in directory d: newest restart.<step>, outputs trimmed to it, in.resume."""
    import glob
    import warnings
    import shlex
    import subprocess
    if not os.path.exists(os.path.join(d, "in.resume")):
        raise SystemExit(f"{d}: no in.resume (build with --checkpoint)")
    if os.path.exists(os.path.join(d, "log.lammps")) and "Total wall" in open(os.path.join(d, "log.lammps")).read():
        print(f"{d}: finished, nothing to resume")
        return
    steps = sorted(int(p.rsplit(".", 1)[1]) for p in glob.glob(os.path.join(d, "restart.*"))
                   if p.rsplit(".", 1)[1].isdigit())
    if not steps:
        raise SystemExit(f"{d}: no restart files yet, start again with {lmp} -in in.compress")
    trim_outputs(d, steps[-1])
    for st in steps[:-1]:                                   # keep only the newest (and its predecessor)
        if st != steps[-2]:
            os.remove(os.path.join(d, f"restart.{st}"))
    if any(w in lmp for w in ("mpirun", "mpiexec", "srun")):
        warnings.warn("resuming on several MPI ranks fails in LAMMPS 30Sep2026 (message truncated in setup); "
                      "resume with serial lmp")
    cmd = shlex.split(lmp) + ["-in", "in.resume", "-log", "log.lammps", "-nocite"]
    print(f"{d}: resume from step {steps[-1]}: {' '.join(cmd)}")
    if not dry_run:
        with open(os.path.join(d, "run.out"), "a") as f:
            subprocess.run(cmd, cwd=d, stdout=f, stderr=subprocess.STDOUT, check=True)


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


def yield_stress(path, offset=0.002):
    """0.2 %-offset yield stress of a stress-strain file (nan if not reached). The elastic slope
    is taken from the points below 40 % of the maximum stress."""
    d = np.loadtxt(path, comments="#", ndmin=2)
    e, sg = d[:, 1], d[:, 2]
    lin = (sg > 0) & (sg < 0.4 * sg.max())
    if lin.sum() < 2:
        return float("nan")
    E = np.polyfit(e[lin], sg[lin], 1)[0]
    over = np.where((e > offset) & (sg < E * (e - offset)))[0]
    return float(sg[over[0]]) if len(over) else float("nan")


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
        b.add_argument("--periodic", action="store_true",
                       help="infinite lattice (periodic x, y, z; lateral stress-free) instead of a block")
        b.add_argument("--offset", nargs=3, type=float, default=(0.0, 0.0, 0.0),
                       help="shift of the TPMS pattern relative to the block, in cells")
        b.add_argument("--erate", type=float, help="strain rate per tau (default 1e-3; 1e-4 with --periodic, "
                       "which needs the box to follow the load)")
        b.add_argument("--strain", type=float, default=0.05)
        b.add_argument("--dump-every", type=float, default=0.01,
                       help="strain between tpms.dump frames (0.01; 0.0025 for a smooth animation)")
        b.add_argument("--out-every", type=float, default=0.001,
                       help="strain between stress_strain.txt rows (0.001; finer to resolve early yield)")
        b.add_argument("--nu", type=float, default=0.25,
                       help="Poisson ratio of the solid (!= 0.25 adds the volumetric bond term)")
        b.add_argument("--yield-strain", type=float, default=0.0, help="bond yield strain (0 = elastic)")
        b.add_argument("--yield-stress", type=float, default=0.0,
                       help="macroscopic yield stress (units of E_s, or GPa with --E-s); sets --yield-strain")
        b.add_argument("--hardening", type=float, default=0.0,
                       help="linear hardening dsigma/deps_p (units of E_s, or GPa with --E-s)")
        b.add_argument("--yield-scatter", type=float, default=0.5,
                       help="bond yield strains spread uniformly over mean x (1 +- this), avoids "
                            "simultaneous yielding of identical bonds (0 = all equal)")
        b.add_argument("--break-strain", type=float, default=0.0, help="bond failure strain (0 = elastic)")
        b.add_argument("--break-triax", type=float, nargs=2, metavar=("D", "REF"), default=None,
                       help="with --break-strain: break strain x exp(-D (eta - REF)), eta = local dilatation / "
                            "bond strain (0.5-2.5x); needs the patched LAMMPS (bond keyword break/triax)")
        b.add_argument("--friction", type=float, default=0.0,
                       help="Coulomb friction coefficient between unbonded particles in contact (0 = "
                            "frictionless repulsion); needs --rebuild and LAMMPS with the GRANULAR package")
        b.add_argument("--break-tension-only", action="store_true",
                       help="with --break-strain: only bonds stretched past it break, and smoothing applies "
                            "to stretched bonds only (LAMMPS breaks compressed bonds too); needs LAMMPS patched "
                            "with patches/lammps-bpm-hybrid-history.patch (bond keyword break/compression no)")
        if name == "build":
            b.add_argument("--checkpoint", type=float, default=0.0,
                           help="write a restart file every this much strain (e.g. 0.01) and in.resume (needs "
                                "--rebuild); after an interruption: meso_tpms.py resume DIR")
            b.add_argument("--relax", type=float, default=0.0,
                           help="relaxation stage before loading, this long in tau (e.g. 20): damped dynamics "
                                "at zero strain, periodic box at zero stress, so the residual forces of the "
                                "packing fade (geometry optimisation of the spring model; 0 = off)")
            b.add_argument("--rebuild", action="store_true",
                           help="rebuild neighbour lists as usual; needs LAMMPS patched with "
                                "patches/lammps-bpm-hybrid-history.patch when the hardening overlay is on "
                                "(unpatched: lists built once); allows --checkpoint and MPI runs")
            b.add_argument("--fatigue", action="store_true",
                           help="stress-controlled compression-compression cycling (needs --periodic): writes "
                                "in.fatigue instead of in.compress (meso_fatigue.py analyze RUN for the cycles)")
            b.add_argument("--fatigue-smax", type=float,
                           help="peak compressive stress of a cycle (MPa with --E-s, else units of E_s)")
            b.add_argument("--fatigue-r", type=float, default=0.1, help="stress ratio sigma_min/sigma_max (0.1)")
            b.add_argument("--fatigue-cycles", type=int, default=15, help="number of cycles (15)")
            b.add_argument("--fatigue-max-strain", type=float, default=0.14,
                           help="collapse: stop when the strain reaches this (0.14)")
            b.add_argument("--fatigue-dump", choices=["peak", "continuous", "none"], default="peak",
                           help="tpms.dump frames: at every peak (default), every --dump-every, or none")
            b.add_argument("--fatigue-damage", nargs="+", metavar="MODE/VALUE",
                           help="bond damage under cycling (patched LAMMPS, needs --rebuild and plastic bonds): "
                                "'cm EF M' (Coffin-Manson per slip reversal, recommended) or "
                                "'pcum ALPHA BETA PTHR' (cumulative slip); see meso_fatigue.py")
            b.add_argument("--tension", action="store_true",
                           help="stretch instead of compress (with --periodic; stress and strain tension positive), "
                                "e.g. to calibrate --break-strain on a periodic solid")
        b.add_argument("--packing", default="fcc", choices=["fcc", "rcp", "shell"],
                       help="particle packing: fcc lattice (default; the calibrations are for it) or a random "
                            "close packing at the same number density, bonds to neighbours within "
                            f"{RCP_CUTOFF:g} contact diameters (stiffness from RCP_FIT), or shell: a random "
                            "packing that follows a constant-thickness sheet wall (implies --wall constant)")
        b.add_argument("--packing-seed", type=int, default=0, help="random seed of --packing rcp / shell")
        b.add_argument("--poly", type=float, default=0.0,
                       help="--packing rcp / shell: polydisperse particles, lognormal diameters with this "
                            "relative SD (0 = equal spheres); equal masses, bonds within RCP_CUTOFF x the mean "
                            "diameter of the pair")
        b.add_argument("--wall", default="level", choices=["level", "constant"],
                       help="sheet wall: level (default; |f| below the level for the density, the thickness "
                            "varies along the surface) or constant (|distance to f = 0| < t/2, t for the density)")
        b.add_argument("--zeta", type=float, default=0.3, help="bond damping, fraction of critical")
        b.add_argument("--E-s", type=float, help="solid Young's modulus, GPa (physical units)")
        b.add_argument("--rho-s", type=float, help="solid density, g/cm3 (physical units)")
        b.add_argument("--cell-size", type=float, help="TPMS cell edge, m (physical units; also converts the "
                       "µm lengths below, 1 mm if not given)")
        if name == "build":
            v = b.add_argument_group("geometry from a voxel image (µCT scan) instead of --surface")
            v.add_argument("--voxels", help="3-D image: .npy, .npz, .tif/.tiff stack, .raw")
            v.add_argument("--voxel-size", type=float, help="voxel edge, µm")
            v.add_argument("--voxel-order", default="zyx", help="axis order of the stored array (zyx)")
            v.add_argument("--threshold", type=float, help="grey value separating solid from empty (Otsu)")
            v.add_argument("--raw-shape", nargs=3, type=int, help=".raw only: shape in the stored order")
            v.add_argument("--raw-dtype", default="uint8", help=".raw only: numpy dtype (uint8)")
        d = b.add_argument_group("defects (lengths in µm; not applied to a fully solid specimen)")
        d.add_argument("--thickness-offset", type=float, default=0.0,
                       help="added to every wall surface, µm (< 0 thins the walls)")
        d.add_argument("--roughness", type=float, default=0.0, help="rms surface height, µm")
        d.add_argument("--roughness-length", type=float, default=50.0, help="roughness correlation length, µm (50)")
        d.add_argument("--porosity", type=float, default=0.0, help="internal pores, fraction of the solid")
        d.add_argument("--pore-radius", type=float, default=20.0, help="mean pore radius, µm (20)")
        d.add_argument("--pore-radius-sd", type=float, default=0.0, help="pore radius standard deviation, µm")
        d.add_argument("--powder", type=float, default=0.0,
                       help="powder particles stuck to the surface, added mass fraction of the solid")
        d.add_argument("--powder-radius", type=float, default=17.5, help="powder particle radius, µm (17.5)")
        d.add_argument("--powder-radius-sd", type=float, default=0.0, help="powder radius standard deviation, µm")
        d.add_argument("--seed", type=int, default=0, help="random seed of the defects")
        d.add_argument("--density-scatter", type=float, default=0.0,
                       help="TPMS only: local density varies smoothly as density x (1 + this x h), h a unit-rms "
                            "Gaussian random field (e.g. 0.09 for a 9 %% wall-thickness spread); uses --seed")
        d.add_argument("--scatter-length", type=float, default=0.5,
                       help="correlation length of --density-scatter, TPMS cells (Gaussian sigma, 0.5)")
        b.add_argument("--out", required=True)
    vz = sub.add_parser("voxelize", help="write a designed TPMS as a voxel image (test the µCT import)")
    vz.add_argument("--surface", default="gyroid", choices=SURFACES)
    vz.add_argument("--phase", default="network", choices=["network", "sheet"])
    vz.add_argument("--density", type=float, default=0.5)
    vz.add_argument("--cells", nargs="+", type=int, default=[2])
    vz.add_argument("--offset", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    vz.add_argument("--voxel-size", type=float, default=20.0, help="voxel edge, µm (20)")
    vz.add_argument("--cell-size", type=float, help="TPMS cell edge, m (1 mm if not given)")
    vz.add_argument("--blur", type=float, default=0.0, help="partial-volume blur, voxels (Gaussian sigma)")
    vz.add_argument("--noise", type=float, default=0.0, help="grey noise, fraction of the full range")
    vz.add_argument("--seed", type=int, default=0)
    vz.add_argument("--out", required=True, help=".npy, or .tif for a TIFF stack (slices along z)")
    rs = sub.add_parser("resume", help="continue an interrupted --checkpoint run from its newest restart file")
    rs.add_argument("dirs", nargs="+", help="run directories (built with --checkpoint)")
    rs.add_argument("--lmp", default="lmp", help="LAMMPS command, e.g. 'mpirun -np 4 /path/to/lmp' (patched)")
    rs.add_argument("--dry-run", action="store_true", help="only trim the outputs and print the command")
    an = sub.add_parser("analyze")
    an.add_argument("files", nargs="+")
    an.add_argument("--fit", nargs=2, type=float, default=(0.002, 0.01))
    a = ap.parse_args()
    import warnings
    warnings.formatwarning = lambda msg, *args, **kw: f"  WARNING: {msg}\n"
    if a.cmd == "analyze":
        analyze(a.files, a.fit)
        return
    if a.cmd == "resume":
        for d in a.dirs:
            resume(d, a.lmp, a.dry_run)
        return
    cells = a.cells * 3 if len(a.cells) == 1 else a.cells
    cell_um = a.cell_size * 1e6 if a.cell_size else 1000.0          # µm lengths -> cell units
    if a.cmd == "voxelize":
        import meso_geometry as mg
        img = mg.voxelize_tpms(a.surface, a.phase, a.density, cells, a.voxel_size / cell_um, a.offset,
                               blur=a.blur, noise=a.noise, seed=a.seed)
        stored = np.transpose(img, (2, 1, 0))                      # zyx, like a scan
        if a.out.lower().endswith((".tif", ".tiff")):
            from PIL import Image
            pages = [Image.fromarray(s) for s in stored]
            pages[0].save(a.out, save_all=True, append_images=pages[1:])
        else:
            np.save(a.out, stored)
        print(f"{a.out}: {img.shape[0]} x {img.shape[1]} x {img.shape[2]} voxels (x y z) of {a.voxel_size:g} µm, "
              f"solid fraction {(img > img.max() / 2).mean():.3f}; stored z, y, x")
        return
    units = physical(a.E_s, a.rho_s, a.cell_size)
    voxels = defects = None
    if a.cmd == "build" and a.voxels:
        import meso_geometry as mg
        if not a.voxel_size:
            ap.error("--voxels needs --voxel-size (µm)")
        voxels = dict(img=mg.load_voxels(a.voxels, a.raw_shape, a.raw_dtype, a.voxel_order),
                      voxel_size=a.voxel_size / cell_um, threshold=a.threshold, path=os.path.abspath(a.voxels))
    if a.thickness_offset or a.roughness or a.porosity or a.powder:
        defects = dict(thickness=a.thickness_offset / cell_um, roughness=a.roughness / cell_um,
                       corr=a.roughness_length / cell_um, porosity=a.porosity, pore_radius=a.pore_radius / cell_um,
                       pore_sd=a.pore_radius_sd / cell_um, powder=a.powder, powder_radius=a.powder_radius / cell_um,
                       powder_sd=a.powder_radius_sd / cell_um, seed=a.seed, cell_um=cell_um)
    erate = a.erate or (1e-4 if a.periodic else 1e-3)
    scale = a.E_s if a.E_s else 1.0                                # GPa -> units of E_s
    H = a.hardening / scale
    ys = a.yield_strain
    if a.yield_stress:
        ys = yield_strain_for(a.yield_stress / scale, a.nu, H)
    combos = ([(a.surface, a.phase, a.density)] if a.cmd == "build" else
              [("solid", "solid", 1.0)] +                  # reference, same set-up
              [(s, p, d) for s in a.surfaces for p in a.phases for d in a.densities])
    for surf, ph, dens in combos:
        out = a.out if a.cmd == "build" else os.path.join(
            a.out, "solid" if surf == "solid" else f"{surf}_{ph}_rho{int(round(100 * dens)):03d}")
        try:
            s = build(surf, ph, dens, cells, a.res, break_strain=a.break_strain, zeta=a.zeta,
                      break_tension_only=a.break_tension_only, break_triax=getattr(a, "break_triax", None),
                      density_scatter=getattr(a, "density_scatter", 0.0), scatter_length=getattr(a, "scatter_length", 0.5),
                      scatter_seed=getattr(a, "seed", 0),
                      periodic=a.periodic, offset=a.offset, nu=a.nu, yield_strain=ys, hardening=H,
                      yield_scatter=a.yield_scatter, voxels=voxels, defects=defects,
                      packing=a.packing, packing_seed=a.packing_seed, wall=a.wall, poly=a.poly)
        except ValueError as e:
            print(f"SKIP {e}")
            continue
        fat = None
        if getattr(a, "fatigue", False):
            if not a.fatigue_smax:
                ap.error("--fatigue needs --fatigue-smax")
            fat = dict(smax=a.fatigue_smax / (1000.0 * a.E_s) if a.E_s else a.fatigue_smax, r=a.fatigue_r,
                       cycles=a.fatigue_cycles, max_strain=a.fatigue_max_strain, dump=a.fatigue_dump,
                       damage=a.fatigue_damage, E_s_GPa=a.E_s)
        elif getattr(a, "fatigue_damage", None):
            ap.error("--fatigue-damage needs --fatigue")
        m = write(s, out, erate, a.strain, a.dump_every, units=units, out_every=a.out_every,
                  tension=getattr(a, "tension", False), checkpoint=getattr(a, "checkpoint", 0.0),
                  rebuild=getattr(a, "rebuild", False), friction=getattr(a, "friction", 0.0),
                  relax=getattr(a, "relax", 0.0), fatigue=fat)
        print(f"{out:40s} {m['n_particles']:>9,d} particles {m['n_bonds']:>10,d} bonds  rho {m['density']:.3f}"
              f"  removed {m['removed']}  steps {m['steps']:,}  erate*H {m['quasi_static_number']:.2g}"
              + (f"  ({m['erate_per_s']:.3g} 1/s)" if units else ""))
        if m.get("voxels"):
            v = m["voxels"]
            print(f"    scan {v['shape']} voxels, {v['voxel_size'] * cell_um:g} µm, threshold {v['threshold']:.4g}; "
                  f"extent {' x '.join(f'{c:.3f}' for c in m['cells'])} cells")
        if m.get("density_scatter"):
            d = m["density_scatter"]
            print(f"    density scatter {d['sd']:g} (length {d['length']:g} cells): per-cell density "
                  f"{d['cell_density_mean']:.3f} +- {d['cell_density_sd']:.3f} ({d['cell_density_min']:.3f}-"
                  f"{d['cell_density_max']:.3f})")
        if m.get("defects"):
            d = m["defects"]
            print(f"    defects: sites {d['sites_design']:,} -> surface {d['sites_after_surface']:,} -> "
                  f"pores {d['sites_after_pores']:,} ({d['pores']} pores, {100 * d['porosity_achieved']:.2f} %) -> "
                  f"powder {d['sites_final']:,} ({d['powder_particles']} particles, +{100 * d['powder_achieved']:.2f} %)")


def analyze(files, window):
    rows = []
    for p in files:
        meta = json.load(open(os.path.join(os.path.dirname(p), "meso.json")))
        E, r2, nu, smax = fit(p, *window)
        sy = yield_stress(p) if meta.get("yield_strain") else float("nan")
        rows.append((meta, E, r2, nu, smax, sy, p))
    # reference: the solid run with the same resolution, cells and test (same rate if available)
    solids = [(m, E) for m, E, *_ in rows if m["surface"] == "solid"]

    def ref(m):
        same = [(s, E) for s, E in solids if s["res"] == m["res"] and s["cells"] == m["cells"]
                and s.get("periodic") == m.get("periodic") and s.get("nu") == m.get("nu")]
        rate = [E for s, E in same if s["erate"] == m["erate"]]
        return rate[0] if rate else (same[0][1] if same else None)
    phys = any(m.get("units") for m, *_ in rows)
    print(f"{'case':30s} {'test':>8s} {'res':>4s} {'erate':>7s} {'rho':>6s} {'E/E_s':>8s} {'E*/E_solid':>10s} "
          f"{'R2':>6s} {'nu':>6s} {'max stress':>10s} {'yield':>8s}" + ("  E* (GPa)  rate (1/s)" if phys else ""))
    for m, E, r2, nu, smax, sy, p in sorted(rows, key=lambda r: (
            r[0]["surface"] != "solid", r[0]["surface"], r[0]["phase"], r[0]["density"], r[0]["res"],
            -r[0]["erate"])):
        Er = ref(m)
        name = ("solid" if m["surface"] == "solid" else "scan" if m["surface"] == "voxels"
                else f"{m['surface']} {m['phase']}") + (" +defects" if m.get("defects") else "")
        test = "periodic" if m.get("periodic") else f"block{m['cells'][0]:g}"
        line = (f"{name:30s} {test:>8s} {m['res']:4d} {m['erate']:7.1e} {m['density']:6.3f} {E:8.4f} "
                f"{E / Er if Er else float('nan'):10.4f} {r2:6.3f} {nu:6.3f} {smax:10.4g} {sy:8.4g}")
        u = m.get("units")
        if u and Er:
            line += f"  {E / Er * u['E_s_GPa']:9.3f}  {m['erate'] / u['tau_s']:10.3g}"
        print(line)
    if not solids:
        print("(add a --surface solid run to normalise by the solid)")


if __name__ == "__main__":
    main()
