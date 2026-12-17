"""
Tests for cg_hea_core. Run from the repository folder:

    python3 -m unittest discover -s tests -v        (or: python3 -m pytest tests)

Unit tests need only numpy. The integration tests (exact CG mapping in FCC and BCC,
EAM, ADP and MEAM including erose_form = 1) run LAMMPS and are skipped when no `lmp` executable is found (set CG_HEA_LMP to
point at one).
"""
import importlib.util, json, os, shutil, sys, tempfile, unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cg_hea_core as core

LMP = os.environ.get("CG_HEA_LMP") or core.find_lammps()


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def read(path):
    with open(path) as f:
        return f.read()


def synthetic_setfl(path, names=("A", "B"), fs=False, Nr=500, Nrho=500, cut=5.5, adp=False):
    """Smooth, physically shaped EAM tables (not a fitted potential) in setfl format;
    adp=True appends dipole u(r) and quadrupole w(r) tables (ADP format)."""
    nel = len(names)
    r = np.linspace(0, cut, Nr)
    dr = r[1]
    rho_grid = np.linspace(0, 40, Nrho)
    drho = rho_grid[1]
    sw = np.where(r < cut, (1 - r / cut) ** 3, 0.0)                  # smooth cutoff
    re = [2.50 + 0.12 * k for k in range(nel)]
    with open(path, "w") as f:
        f.write("synthetic test potential\nnot for production\n\n")
        f.write(f"{nel} {' '.join(names)}\n{Nrho} {drho:.10e} {Nr} {dr:.10e} {cut:.10e}\n")
        for k, nm in enumerate(names):
            f.write(f"{k+1} {50.0 + 20*k:.4f} {re[k]*np.sqrt(2):.4f} fcc\n")
            F = -(1.5 + 0.3 * k) * np.sqrt(rho_grid)
            f.write("\n".join(f"{v:.12e}" for v in F) + "\n")
            for j in range(nel if fs else 1):
                rho = 3.0 * np.exp(-1.6 * (r / re[k] - 1)) * sw * (1 + 0.05 * j)
                f.write("\n".join(f"{v:.12e}" for v in rho) + "\n")
        for i in range(nel):
            for j in range(i + 1):
                rr = 0.5 * (re[i] + re[j])
                rs = np.maximum(r, 0.5)
                phi = (0.6 * np.exp(-6.0 * (rs / rr - 1)) - 1.1 * np.exp(-3.0 * (rs / rr - 1))) * sw
                f.write("\n".join(f"{v:.12e}" for v in rs * phi) + "\n")
        if adp:
            for amp in (0.05, 0.02):                                   # u, then w
                for i in range(nel):
                    for j in range(i + 1):
                        tab = amp * (1 + 0.1 * (i + j)) * np.exp(-r / 1.5) * sw
                        f.write("\n".join(f"{v:.12e}" for v in tab) + "\n")


MEAM_LIB = """# test library (Ni, W entries of the LAMMPS library.meam)
'Ni'        'fcc'   12.     28           58.71
4.99        2.45    2.20    6.00         2.20  3.52    4.45    0.94
1.0         3.57            1.60         3.70          1.0    1
'W'         'bcc'   8.      74           183.85
5.62777409  3.978   1.00    1.00065894   1.00  3.165   8.66    0.98
1.0         3.16          8.25         -2.7          1.      0
"""


class TestLattices(unittest.TestCase):
    def test_counts_and_nearest_neighbours(self):
        for kind, per, nn in (("fcc", 4, 1 / np.sqrt(2)), ("bcc", 2, np.sqrt(3) / 2)):
            a, nc = 3.3, 3
            pos = core.lattice(kind, a, nc)
            self.assertEqual(len(pos), per * nc**3)
            L = nc * a
            d = pos[1:] - pos[0]
            d -= L * np.round(d / L)
            dist = np.linalg.norm(d, axis=1)
            self.assertAlmostEqual(dist.min(), nn * a, places=10)
            self.assertEqual(int(np.sum(np.isclose(dist, nn * a))), len(core.NN_OFFSETS[kind]))

    def test_original_fcc_order_preserved(self):
        base = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
        g = np.stack(np.meshgrid(*[np.arange(3)]*3, indexing="ij"), -1).reshape(-1, 3)
        ref = ((g[:, None, :] + base[None]).reshape(-1, 3) * 3.6)
        np.testing.assert_allclose(core.fcc(3.6, 3), ref)

    def test_vegard_volume_conversion(self):
        ref = {"X": ("fcc", 3.6), "Y": ("bcc", 2.9)}
        self.assertAlmostEqual(core.vegard_a0(ref, ["X"], [1], "fcc"), 3.6)
        self.assertAlmostEqual(core.vegard_a0(ref, ["X"], [1], "bcc"), (2 * 3.6**3 / 4) ** (1/3))
        v = 0.5 * 3.6**3 / 4 + 0.5 * 2.9**3 / 2
        self.assertAlmostEqual(core.vegard_a0(ref, ["X", "Y"], [1, 1], "bcc"), (2 * v) ** (1/3))
        self.assertIsNone(core.vegard_a0({"Z": ("b1", 4.0)}, ["Z"], [1], "fcc"))


class TestChemistry(unittest.TestCase):
    def test_exact_counts(self):
        rng = np.random.default_rng(0)
        for N, comp in ((1000, [0.29, 0.71]), (10, [0.4, 0.35, 0.25]), (32001, [0.2] * 5)):
            t = core.assign_species(N, comp, rng)
            counts = np.bincount(t, minlength=len(comp) + 1)[1:]
            self.assertEqual(counts.sum(), N)
            self.assertTrue(np.all(np.abs(counts - np.array(comp) / sum(comp) * N) < 1))

    def test_entropy_classes(self):
        self.assertIn("HEA", core.entropy_class([1] * 5)[1])
        self.assertIn("MEA", core.entropy_class([1] * 3)[1])
        self.assertIn("low", core.entropy_class([1, 1])[1])
        self.assertEqual(core.entropy_class([0.3, 0.3, 0.3, 0.1])[2], 4)


class TestEAMRescaling(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _roundtrip(self, fs):
        src = os.path.join(self.tmp, "ab.eam.fs" if fs else "ab.eam.alloy")
        synthetic_setfl(src, fs=fs)
        info = core.load_potential("eamfs" if fs else "eam", potential=src)
        n = 3
        pair = core.rescale_potential(info, n, self.tmp, ["A", "B"])
        d0 = core.read_setfl(src, fs=fs)
        d1 = core.read_setfl(os.path.join(self.tmp, pair.cg_files[0]), fs=fs)
        self.assertAlmostEqual(d1["dr"], n * d0["dr"], places=12)
        self.assertAlmostEqual(d1["cut"], n * d0["cut"], places=12)
        self.assertEqual(d1["drho"], d0["drho"])
        for e0, e1 in zip(d0["E"], d1["E"]):
            self.assertAlmostEqual(e1["mass"], n**3 * e0["mass"], places=6)
            np.testing.assert_allclose(e1["F"], n**3 * e0["F"], rtol=1e-14)
            for r0, r1 in zip(e0["rho"], e1["rho"]):
                np.testing.assert_allclose(r1, r0, rtol=1e-14)
        for z0, z1 in zip(d0["z2r"], d1["z2r"]):
            np.testing.assert_allclose(z1, n**4 * z0, rtol=1e-14)
        self.assertEqual(pair.coeff("cg", ["B", "A"]), f"pair_coeff * * {pair.cg_files[0]} B A")

    def test_alloy(self):
        self._roundtrip(False)

    def test_adp(self):
        src = os.path.join(self.tmp, "ab.adp")
        synthetic_setfl(src, adp=True)
        self.assertEqual(core.detect_pair_style(src), "adp")
        info = core.load_potential("adp", potential=src)
        n = 4
        pair = core.rescale_potential(info, n, self.tmp, ["A", "B"])
        self.assertEqual(pair.style, "pair_style adp")
        d0 = core.read_setfl(src)
        d1 = core.read_setfl(os.path.join(self.tmp, pair.cg_files[0]))
        self.assertEqual(d1["kind"], "adp")
        for a, b in zip(d0["u"], d1["u"]):
            np.testing.assert_allclose(b, np.sqrt(n) * a, rtol=1e-14)
        for a, b in zip(d0["w"], d1["w"]):
            np.testing.assert_allclose(b, a / np.sqrt(n), rtol=1e-14)
        with self.assertRaises(core.PotentialError):
            core.load_potential("eam", potential=src)          # ADP given as eam/alloy

    def test_fortran_exponents(self):
        src = os.path.join(self.tmp, "d.eam.alloy")
        synthetic_setfl(src)
        write(src, read(src).replace("e-0", "D-0"))
        d = core.read_setfl(src)
        self.assertTrue(np.all(np.isfinite(d["E"][0]["F"])))

    def test_fs(self):
        self._roundtrip(True)

    def test_flavour_detection_and_errors(self):
        src = os.path.join(self.tmp, "x.setfl")
        synthetic_setfl(src, fs=True)
        self.assertEqual(core.detect_pair_style(src), "eamfs")
        with self.assertRaises(core.PotentialError):
            core.load_potential("eam", potential=src)          # fs file given as eam/alloy
        bad = os.path.join(self.tmp, "bad.eam.alloy")
        write(bad, "not\na\npotential\n")
        with self.assertRaises(core.PotentialError):
            core.load_potential("eam", potential=bad)


class TestMEAMRescaling(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.lib = os.path.join(self.tmp, "lib.meam")
        write(self.lib, MEAM_LIB)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_library_and_params(self):
        par = os.path.join(self.tmp, "NiW.meam")
        write(par, "# no rc here: LAMMPS default 4.0 must be rescaled too\n"
                             "Ec(1,2) = 6.0\nre(1,2) = 2.6\ndelta(1,2) = 0.1\n"
                             "alpha(1,2) = 5.0\nzbl(1,1) = 1\nnn2(1,2) = 1\n")
        info = core.load_potential("meam", library=self.lib, params=par)
        self.assertEqual(info.elements, ["Ni", "W"])
        self.assertEqual(info.param_index_max, 2)
        self.assertEqual(core.classify_meam_file(par), "params")
        self.assertEqual(core.classify_meam_file(self.lib), "library")
        n = 4
        pair = core.rescale_potential(info, n, self.tmp, ["W", "Ni"])
        self.assertEqual(pair.lib_elements, ["Ni", "W"])        # library order (dedicated library)
        lib1 = core.read_meam_library(os.path.join(self.tmp, pair.cg_files[0]))
        for e0, e1 in zip(core.read_meam_library(self.lib), lib1):
            self.assertAlmostEqual(float(e1["atwt"]), n**3 * float(e0["atwt"]))
            self.assertAlmostEqual(float(e1["esub"]), n**3 * float(e0["esub"]))
            self.assertAlmostEqual(float(e1["alat"]), n * float(e0["alat"]))
            self.assertEqual(e1["alpha"], e0["alpha"])
        txt = read(os.path.join(self.tmp, pair.cg_files[1]))
        for line in ("Ec(1,2) = 384.0", "re(1,2) = 10.4", "delta(1,2) = 6.4", "alpha(1,2) = 5.0",
                     "rc = 16.0", "delr = 0.4", "zbl(1,1) = 0", "zbl(1,2) = 0", "zbl(2,2) = 0"):
            self.assertIn(line, txt)
        self.assertNotIn("zbl(1,1) = 1", txt)
        aa0 = read(os.path.join(self.tmp, pair.aa0_files[1]))
        self.assertIn("Ec(1,2) = 6.0", aa0)
        self.assertIn("zbl(2,2) = 0", aa0)
        self.assertEqual(pair.coeff("aa", ["W"]), "pair_coeff * * lib.meam Ni W NiW.meam W")

    def test_no_parameter_file(self):
        info = core.load_potential("meam", library=self.lib)
        pair = core.rescale_potential(info, 2, self.tmp, ["Ni"], ["Ni", "W"])
        self.assertEqual(pair.aa_files[1], "NULL")
        txt = read(os.path.join(self.tmp, pair.cg_files[1]))
        self.assertIn("rc = 8.0", txt)
        self.assertIn("zbl(1,2) = 0", txt)

    def test_erose_form_1_repuls_is_a_length(self):
        for form, repuls in ((0, 0.3), (1, 0.9), (2, 0.3)):      # n = 3
            par = os.path.join(self.tmp, f"f{form}.meam")
            write(par, f"erose_form = {form}\nrepuls(1,1) = 0.3\nattrac(1,1) = 0.1\n")
            info = core.load_potential("meam", library=self.lib, params=par)
            self.assertEqual(info.erose_form, form)
            pair = core.rescale_potential(info, 3, self.tmp, ["Ni"], ["Ni", "W"])
            cg = {k + idx: core._num(v) for k, idx, v, _ in
                  core.parse_meam_params(os.path.join(self.tmp, pair.cg_files[1]))}
            self.assertAlmostEqual(cg["repuls(1,1)"], repuls)
            self.assertAlmostEqual(cg["attrac(1,1)"], 0.1)

    def test_strict_parameter_parsing(self):
        for bad in ("foo(1,1) = 2.0\n", "Ec(1,1) 4.0\n", "Ec(0,1) = 4.0\n"):
            par = os.path.join(self.tmp, "bad.meam")
            write(par, bad)
            with self.assertRaises(core.PotentialError):
                core.load_potential("meam", library=self.lib, params=par)

    def test_zbl_detection(self):
        par = os.path.join(self.tmp, "z.meam")
        write(par, "zbl(1,1) = 0\nzbl(1,2) = 0\n")
        e = core.parse_meam_params(par)
        self.assertEqual(core.meam_zbl_active(e, 2), [(2, 2)])  # default is on
        write(par, "zbl(1,1) = 0\nzbl(1,2) = 0\nzbl(2,2) = 0\n")
        self.assertEqual(core.meam_zbl_active(core.parse_meam_params(par), 2), [])

    def test_index_beyond_element_list(self):
        par = os.path.join(self.tmp, "p.meam")
        write(par, "Ec(1,3) = 5.0\n")
        info = core.load_potential("meam", library=self.lib, params=par)
        with self.assertRaises(core.PotentialError):
            core.rescale_potential(info, 2, self.tmp, ["Ni"], ["Ni", "W"])


class TestGeometry(unittest.TestCase):
    def test_density_target(self):
        for kind in ("fcc", "bcc"):
            for phase in ("network", "sheet"):
                g = core.build_geometry(kind, 10.0, 12, "gyroid", 1, phase, density=0.3)
                self.assertAlmostEqual(g.fill, 0.3, delta=0.005)
                self.assertEqual(g.phase, phase)

    def test_auto_phase_matches_original(self):
        g = core.build_geometry("fcc", 10.0, 10, "gyroid", 1, "auto", 0.0)
        self.assertEqual((g.phase, g.level), ("network", 0.0))
        g = core.build_geometry("fcc", 10.0, 10, "gyroid", 1, "auto", 0.3)
        self.assertEqual(g.phase, "sheet")

    def test_prune_removes_isolated_beads(self):
        for kind in ("fcc", "bcc"):
            idx = core.lattice_index(kind, 4)              # half-lattice indices 0..7
            keep = idx[:, 0] < 4                           # solid slab x < L/2
            j = int(np.flatnonzero(idx[:, 0] == 6)[0])     # a bead in the middle of the gap
            keep[j] = True
            c = core.coordination(idx, keep, kind, 4)
            self.assertEqual(c[j], 0)
            k2, removed = core.prune(idx, keep, kind, 4, 3)
            self.assertFalse(k2[j])
            self.assertEqual(removed, 1)                   # the slab itself is untouched

    def test_full_lattice_coordination(self):
        for kind in ("fcc", "bcc"):
            idx = core.lattice_index(kind, 3)
            c = core.coordination(idx, np.ones(len(idx), bool), kind, 3)
            self.assertTrue(np.all(c == len(core.NN_OFFSETS[kind])))


class TestMatrix(unittest.TestCase):
    """Carving TPMS geometries out of an existing structure (e.g. the user's polycrystal)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        rng = np.random.default_rng(3)
        pos = core.lattice("bcc", 3.3, 6) + 0.05 * rng.normal(size=(432, 3))
        self.types = core.assign_species(432, [0.5, 0.25, 0.25], rng)
        L, lo = 6 * 3.3, -2.0
        lines = ["LAMMPS data file via write_data", "", "432 atoms", "3 atom types", ""]
        lines += [f"{lo} {lo + L} {ax}lo {ax}hi" for ax in "xyz"]
        lines += ["", "Masses", "", "1 47.867", "2 91.224", "3 92.906", "", "Atoms # atomic", ""]
        order = rng.permutation(432)                         # unsorted ids, image flags
        for i in order:
            x, y, z = pos[i] + lo + np.array([L, 0, -L]) * (i % 2)
            lines.append(f"{i+1} {self.types[i]} {x:.6f} {y:.6f} {z:.6f} {i % 2} 0 {-(i % 2)}")
        lines += ["", "Velocities", ""] + [f"{i+1} 0.1 0.0 0.0" for i in range(432)]
        self.path = os.path.join(self.tmp, "poly.data")
        write(self.path, "\n".join(lines) + "\n")
        self.L = L

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_reader(self):
        m = core.read_lammps_data(self.path)
        self.assertEqual(len(m["pos"]), 432)
        np.testing.assert_array_equal(m["types"], self.types)       # sorted back by id
        np.testing.assert_allclose(m["box"], self.L)
        self.assertTrue(np.all((m["pos"] >= 0) & (m["pos"] < self.L)))
        self.assertEqual(m["masses"][2], 91.224)

    def test_reader_refuses_unsupported(self):
        txt = read(self.path)
        bad = os.path.join(self.tmp, "bad.data")
        write(bad, txt.replace("Atoms # atomic", "Atoms # sphere"))
        with self.assertRaises(ValueError):
            core.read_lammps_data(bad)
        write(bad, txt.replace("3 atom types\n", "3 atom types\n0.5 0.0 0.0 xy xz yz\n"))
        with self.assertRaises(ValueError):
            core.read_lammps_data(bad)

    def test_carve_density(self):
        m = core.read_lammps_data(self.path)
        for phase in ("network", "sheet"):
            keep, ph, lev, pk = core.carve_matrix(m, "gyroid", 1, phase, 0.0, 0.4)
            self.assertAlmostEqual(keep.mean(), 0.4, delta=0.01)
            self.assertEqual(ph, phase)

    def test_charge_style_random_species_noncubic(self):
        """OVITO/Atomsk-style template: atom_style charge, pure element, 3:3:1 box."""
        pos = core.lattice("bcc", 3.3, 6)
        pos = np.vstack([pos + [dx, dy, 0] for dx in (0, 19.8, 39.6) for dy in (0, 19.8, 39.6)])
        lines = ["# LAMMPS data file written by OVITO", "", f"{len(pos)} atoms", "3 atom types", "",
                 "-29.7 29.7 xlo xhi", "-29.7 29.7 ylo yhi", "-9.9 9.9 zlo zhi", "", "Masses", "",
                 "1 47.867  # Ti", "2 92.906  # Nb", "3 95.95  # Mo", "", "Atoms  # charge", ""]
        lines += [f"{i+1} 1 0.0 {x-29.7:.6f} {y-29.7:.6f} {z-9.9:.6f}" for i, (x, y, z) in enumerate(pos)]
        path = os.path.join(self.tmp, "tpl.data")
        write(path, "\n".join(lines) + "\n")
        m = core.read_lammps_data(path)
        self.assertEqual(m["style"], "charge")
        np.testing.assert_allclose(m["box"], [59.4, 59.4, 19.8])
        keep, ph, lev, pk = core.carve_matrix(m, "gyroid", 1, "network", 0.0, 0.5)
        self.assertEqual(pk.tolist(), [3, 3, 1])                     # cubic 19.8 A cells
        pot = os.path.join(self.tmp, "ABC.eam.alloy")
        synthetic_setfl(pot, names=("A", "B", "C"))
        cfg = core.Config(pair="eam", potential=pot, elements=["A", "B", "C"], n=1, a0=3.3,
                          matrix=path, matrix_species="random", composition=[0.5, 0.3, 0.2],
                          density=1.0, outdir=os.path.join(self.tmp, "o"), seed=5)
        s = core.run_pipeline(cfg, core.Session(log=lambda *_: None))
        self.assertEqual(s["n_beads"], len(pos))
        self.assertEqual([s["counts"][e] for e in "ABC"], [1944, 1166, 778])   # exact counts
        cfg.density, cfg.outdir = 0.4, os.path.join(self.tmp, "o2")
        s2 = core.run_pipeline(cfg, core.Session(log=lambda *_: None))
        self.assertEqual(s2["tpms_periods"], [3, 3, 1])
        self.assertAlmostEqual(s2["fill"], 0.4, delta=0.01)

    def test_fit_modulus(self):
        eps = np.linspace(0, 0.02, 41)
        sig = 25.0 * eps + 0.01 + 0.001 * np.sin(300 * eps)
        f = os.path.join(self.tmp, "x_stress_strain.txt")
        write(f, "# fix ave/time\n# TimeStep v_strain v_stress\n" +
              "".join(f"{i} {e} {s}\n" for i, (e, s) in enumerate(zip(eps, sig))))
        E, c, r2, k = core.fit_modulus(f, 0.002, 0.01)
        self.assertAlmostEqual(E, 25.0, delta=0.3)
        self.assertGreater(r2, 0.99)
        self.assertEqual(k, 17)

    @unittest.skipUnless(LMP, "LAMMPS executable not found")
    def test_pipeline_with_matrix(self):
        pot = os.path.join(self.tmp, "ABC.eam.alloy")
        synthetic_setfl(pot, names=("A", "B", "C"))
        cfg = core.Config(pair="eam", potential=pot, elements=["A", "B", "C"], lattice="bcc",
                          n=2, a0=3.3, matrix=self.path, surface="gyroid", density=0.5,
                          lmp=LMP, outdir=os.path.join(self.tmp, "out"), crush=True,
                          crush_strain=0.03)
        s = core.run_pipeline(cfg, core.Session(log=lambda *_: None))
        self.assertAlmostEqual(s["fill"], 0.5, delta=0.01)
        np.testing.assert_allclose(s["box_vector"], 2 * self.L)
        self.assertEqual(sum(s["counts"].values()), s["n_beads"])
        self.assertAlmostEqual(s["composition"][0], 0.5, delta=1e-9)  # taken from the file
        out = read(os.path.join(s["outdir"], s["prefix"] + ".data"))
        self.assertIn(f"0.0 {2*self.L:.8f} xlo xhi", out)


class TestGeometrySweep(unittest.TestCase):
    """examples/geometry_sweep.py: generate from a matrix, then summarise fake results."""

    def test_generate_and_summarize(self):
        import subprocess
        tmp = tempfile.mkdtemp()
        try:
            pot = os.path.join(tmp, "AB.eam.alloy")
            synthetic_setfl(pot)
            t = core.assign_species(2 * 8**3, [0.5, 0.5], np.random.default_rng(0))
            mat = os.path.join(tmp, "m.data")
            core.write_data(mat, core.lattice("bcc", 3.3, 8), t, 8 * 3.3, [50.0, 70.0], "m")
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples",
                                  "geometry_sweep.py")
            root = os.path.join(tmp, "sw")
            def sweep(root, periods, stiffer):
                out = subprocess.run([sys.executable, script, "generate", "--pair", "eam",
                                      "--potential", pot, "--elements", "A", "B", "--matrix", mat,
                                      "--surfaces", "gyroid", "--sheet", "--densities", "0.3",
                                      "0.5", "--seeds", "1", "--periods", str(periods),
                                      "--outroot", root], capture_output=True, text=True)
                self.assertEqual(out.returncode, 0, out.stderr)
                runs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
                self.assertEqual(runs, ["bulk_s1", "gyroid_network_rho030_s1",
                                        "gyroid_network_rho050_s1"])
                self.assertEqual(read(os.path.join(root, "run_all.sh")).count("$LMP -in"), 3)
                for d in runs:
                    s = json.loads(read(os.path.join(root, d, [f for f in os.listdir(
                        os.path.join(root, d)) if f.endswith("_summary.json")][0])))
                    self.assertEqual(s["tpms_periods"], [periods] * 3)
                    E = 50.0 if d.startswith("bulk") else stiffer * 50.0 * 0.6 * s["fill"]**2
                    eps = np.linspace(0, 0.03, 61)                            # C 0.6, m 2
                    write(os.path.join(root, d, s["prefix"] + "_stress_strain.txt"),
                          "# t\n# TimeStep v_strain v_stress\n" +
                          "".join(f"{i} {e} {E * e}\n" for i, e in enumerate(eps)))

            sweep(root, 1, 1.0)
            out = subprocess.run([sys.executable, script, "summarize", "--outroot", root,
                                  "--target", "5"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("C = 0.600  m = 2.00", out.stdout)
            self.assertIn("rho = 0.408 for E* = 5 GPa", out.stdout)   # (5/30)^(1/2)
            self.assertNotIn("Size effect", out.stdout)
            # a second sweep with half the TPMS cell, 10 % stiffer lattices: size-effect table
            root2 = os.path.join(tmp, "sw2")
            sweep(root2, 2, 1.1)
            out = subprocess.run([sys.executable, script, "summarize", "--outroot", root, root2],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("2.64 nm   1.32 nm", out.stdout)
            # same fill (0.30 in both) -> 0.1 / 1.05 = 9.5 %
            self.assertRegex(out.stdout, r"gyroid_network\s+0\.30\s+0\.055\s+0\.060\s+9\.5 %")
        finally:
            shutil.rmtree(tmp)


class TestSweepSeparateBulk(unittest.TestCase):
    """A bulk-only sweep plus a lattice sweep with --no-bulk, joined by summarize --bulk-root."""

    def test_bulk_root(self):
        import subprocess
        tmp = tempfile.mkdtemp()
        try:
            pot = os.path.join(tmp, "AB.eam.alloy")
            synthetic_setfl(pot)
            t = core.assign_species(2 * 8**3, [0.5, 0.5], np.random.default_rng(0))
            mat = os.path.join(tmp, "m.data")
            core.write_data(mat, core.lattice("bcc", 3.3, 8), t, 8 * 3.3, [50.0, 70.0], "m")
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples",
                                  "geometry_sweep.py")
            base = [sys.executable, script, "generate", "--pair", "eam", "--potential", pot,
                    "--elements", "A", "B", "--matrix", mat, "--seeds", "1", "--load",
                    "compression", "--strain", "0.05", "--rate", "5e-5"]
            bulk, lat = os.path.join(tmp, "bulk"), os.path.join(tmp, "lat")
            out = subprocess.run(base + ["--surfaces", "--sheet", "--outroot", bulk],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual([d for d in os.listdir(bulk) if os.path.isdir(os.path.join(bulk, d))],
                             ["bulk_s1"])
            out = subprocess.run(base + ["--surfaces", "gyroid", "--sheet", "--densities", "0.4",
                                         "0.6", "--no-bulk", "--outroot", lat],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            runs = sorted(d for d in os.listdir(lat) if os.path.isdir(os.path.join(lat, d)))
            self.assertEqual(runs, ["gyroid_network_rho040_s1", "gyroid_network_rho060_s1"])
            for root, d in [(bulk, "bulk_s1")] + [(lat, r) for r in runs]:
                s = json.loads(read(os.path.join(root, d, [f for f in os.listdir(
                    os.path.join(root, d)) if f.endswith("_summary.json")][0])))
                self.assertEqual(s["compression_steps"], round(0.05 / (5e-5 * 0.001)))
                E = 60.0 if d.startswith("bulk") else 60.0 * 0.5 * s["fill"]**2   # C 0.5, m 2
                eps = np.linspace(0, 0.05, 101)
                write(os.path.join(root, d, s["prefix"] + "_stress_strain.txt"),
                      "# t\n# TimeStep v_strain v_stress\n" +
                      "".join(f"{i} {e} {E * e}\n" for i, e in enumerate(eps)))
            out = subprocess.run([sys.executable, script, "summarize", "--outroot", lat,
                                  "--bulk-root", bulk, "--fit-window", "0", "0.01"],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("E_bulk = 60.00 GPa from", out.stdout)
            self.assertIn("C = 0.500  m = 2.00", out.stdout)
            out = subprocess.run(base + ["--surfaces", "--sheet", "--no-bulk", "--outroot",
                                         os.path.join(tmp, "none")], capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)
        finally:
            shutil.rmtree(tmp)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs SciPy")
class TestRemoveDoubles(unittest.TestCase):
    """examples/remove_doubles.py: Atomsk's -rmd rule (earlier atom stays, periodic box)."""

    def test_doubles_removed(self):
        import subprocess
        tmp = tempfile.mkdtemp()
        try:
            a, nc = 3.3, 4
            lat = core.lattice("bcc", a, nc)
            L = nc * a
            extra = lat[[0, 5, 9]] + [0.3, 0.0, 0.0]               # doubles after the originals
            edge = np.array([[L - 0.2, lat[0, 1], lat[0, 2]]])        # double of atom 0 across x
            pos = np.vstack([lat, extra, edge])
            src, dst = os.path.join(tmp, "in.lmp"), os.path.join(tmp, "out.lmp")
            core.write_data(src, pos, np.ones(len(pos), int), L, [47.867], "doubles")
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples",
                                  "remove_doubles.py")
            out = subprocess.run([sys.executable, script, src, dst, "2.0"], capture_output=True,
                                 text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("removed 4, kept 128", out.stdout)
            m = core.read_lammps_data(dst)
            self.assertEqual(len(m["pos"]), len(lat))
            np.testing.assert_allclose(m["pos"], lat, atol=1e-9)
        finally:
            shutil.rmtree(tmp)


@unittest.skipUnless(importlib.util.find_spec("scipy") and importlib.util.find_spec("matplotlib"),
                     "needs SciPy and matplotlib")
class TestMesoAnimate(unittest.TestCase):
    """examples/meso_animate.py: local strain estimator and frame rendering."""

    @staticmethod
    def _module():
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
        import meso_animate
        return meso_animate

    @staticmethod
    def _fcc(n, a):
        g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
        return a * (g[:, None, :] + basis[None]).reshape(-1, 3)

    def test_affine_strain_is_exact_inside(self):
        A = self._module()
        a = 0.1
        X0 = self._fcc(6, a)
        pairs = A.neighbour_pairs(X0, a)
        g = 0.04                                                  # simple shear x-z
        F = np.array([[1, 0, g], [0, 1, 0], [0, 0, 1.0]])
        eta = A.local_shear_strain(X0, X0 @ F.T, pairs, a)
        exact = np.sqrt(g**2 / 4 + g**4 / 12)
        inner = np.all((X0 > 1.5 * a) & (X0 < X0.max(0) - 1.5 * a), axis=1)
        np.testing.assert_allclose(eta[inner], exact, rtol=1e-9)
        self.assertTrue(np.all(np.abs(eta - exact) < 0.1 * exact))  # surfaces within 10 %
        self.assertTrue(np.allclose(A.local_shear_strain(X0, X0 + 0.3, pairs, a), 0))  # rigid shift
        # periodic: wrapped coordinates of a uniaxially compressed box give the same strain
        box = np.array([[0, 6 * a]] * 3)
        pp = A.neighbour_pairs(X0, a, box)
        L0 = box[:, 1] - box[:, 0]
        Fz = np.diag([1, 1, 0.97])
        x = np.mod(X0 @ Fz.T + 0.05, L0 * np.diag(Fz))
        eta = A.local_shear_strain(X0, x, pp, a, L0, L0 * np.diag(Fz))
        Ez = 0.5 * (0.97**2 - 1)
        np.testing.assert_allclose(eta, np.sqrt(2 * Ez**2 / 6), rtol=1e-9)

    def test_render_synthetic_run(self):
        import json, tempfile, shutil
        A = self._module()
        a = 0.1
        X0 = self._fcc(4, a)
        typ = np.ones(len(X0), int)
        typ[X0[:, 2] < 0.05] = 2
        typ[X0[:, 2] > X0[:, 2].max() - 0.05] = 3
        tmp = tempfile.mkdtemp()
        try:
            json.dump(dict(a=a, cells=[1, 1, 1], surface="solid", nu=0.25, n_particles=len(X0),
                           strain=0.02, periodic=False), open(os.path.join(tmp, "meso.json"), "w"))
            with open(os.path.join(tmp, "tpms.dump"), "w") as f:
                for step, e in ((0, 0.0), (100, 0.01), (200, 0.02)):
                    x = X0 * [1, 1, 1 - e]
                    f.write(f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{len(x)}\n"
                            "ITEM: BOX BOUNDS ss ss ss\n" + "0 0.4\n" * 3 + "ITEM: ATOMS id type x y z c_nb\n")
                    for i, (t, p) in enumerate(zip(typ, x)):
                        f.write(f"{i + 1} {t} {p[0]} {p[1]} {p[2]} 12\n")
                f.write("ITEM: TIMESTEP\n300\nITEM: NUMBER OF ATOMS\n256\n")   # truncated frame
            np.savetxt(os.path.join(tmp, "stress_strain.txt"),
                       [[s, s / 1e4, s / 1e4] for s in range(0, 201, 20)], header="step strain stress")
            out = os.path.join(tmp, "anim")
            A.main([tmp, "--out", out, "--frames-only", "--size", "6.4", "3.6"])
            self.assertEqual(sorted(os.listdir(out + "_frames")), ["f0000.png", "f0001.png", "f0002.png"])
            self.assertEqual(A.default_titles(json.load(open(os.path.join(tmp, "meso.json"))))[0],
                             "solid block, 1 × 1 × 1 cells: mesoscale compression")
        finally:
            shutil.rmtree(tmp)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs SciPy")
class TestMeso(unittest.TestCase):
    """meso_tpms.py: bonded-particle specimens (FCC, first + second neighbour springs)."""

    def test_build_and_write(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        import meso_tpms as M
        s = M.build("solid", "solid", 1.0, (1, 1, 1), 4)
        self.assertEqual(len(s["pos"]), 4 * 4**3)
        self.assertAlmostEqual(s["density"], 1.0)
        k1, k2 = s["k"]
        self.assertAlmostEqual(2.5 * k1 / s["a"], 1.0)        # E_s = 1
        self.assertAlmostEqual(k2 / k1, 0.25)                  # isotropic FCC (Zener A = 1)
        for surf in M.SURFACES:
            for ph in ("network", "sheet"):
                g = M.build(surf, ph, 0.5, (2, 2, 2), 8)
                self.assertTrue(abs(g["density"] - 0.5) < 0.02, (surf, ph, g["density"]))
                self.assertTrue(all(n > 0 for n in g["grips"]))
        with tempfile.TemporaryDirectory() as d:
            m = M.write(M.build("gyroid", "network", 0.5, (1, 1, 1), 6), d, erate=1e-3, strain=0.01)
            run = read(os.path.join(d, "in.compress"))
            self.assertIn("bond_style      bpm/spring break no smooth no", run)
            self.assertIn("fix             mvT gripT move linear 0.0 0.0 -${vpush}", run)
            data = read(os.path.join(d, "tpms.data"))
            self.assertIn(f"{m['n_particles']} atoms", data)
            self.assertIn(f"{m['n_bonds']} bonds", data)
            self.assertEqual(m["steps"], round(0.01 / (1e-3 * m["dt"])))

    def test_periodic_nu_plastic_units(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        import meso_tpms as M
        # periodic solid: every particle has its 12 + 6 neighbours across the boundaries
        s = M.build("solid", "solid", 1.0, (1, 1, 1), 4, periodic=True)
        n = len(s["pos"])
        self.assertEqual((len(s["bonds"][0]), len(s["bonds"][1])), (6 * n, 3 * n))
        self.assertTrue((s["types"] == 1).all())                       # no grips
        # Poisson ratio: exact affine relations of the volumetric term
        c, e = M.nu_coefficients(0.37)
        self.assertAlmostEqual((3 - 2 * c) / (2 * (6 + c)), 0.37)
        self.assertAlmostEqual(15 * (1 + c) / (6 + c) / 2.5, e)
        self.assertEqual(M.nu_coefficients(0.25), (0.0, 1.0))
        with self.assertRaises(ValueError):
            M.nu_coefficients(0.5)
        with self.assertRaises(ValueError):                             # plasticity needs nu >= 0.25
            M.build("solid", "solid", 1.0, (1, 1, 1), 4, nu=0.2, yield_strain=0.01)
        # plastic + non-yielding networks: shear and bulk moduli add up to E = 1, nu = 0.37
        H = 2.5 / 65.75
        hp = M.build("solid", "solid", 1.0, (1, 1, 1), 4, periodic=True, nu=0.37,
                     yield_strain=0.0065, hardening=H)
        a, ov = hp["a"], hp["overlay"]
        G_p, ko = hp["k"][0] / a, ov["k"][0] / a
        self.assertAlmostEqual(G_p + (1 + ov["c"]) * ko, 1 / (2 * 1.37))
        self.assertAlmostEqual(5 / 3 * (G_p + ko), 1 / (3 * (1 - 0.74)))
        self.assertAlmostEqual((1 + ov["c"]) * ko, M.hardening_shear(H, 0.37))
        self.assertAlmostEqual(ov["av"][0], ov["c"] * ov["k"][0] * a / 2**0.5)
        eps = M.yield_strain_for(0.0102, 0.37, H)
        self.assertAlmostEqual(4.05 * G_p * eps + 0.049 * M.hardening_shear(H, 0.37), 0.0102)
        self.assertIsNone(M.build("solid", "solid", 1.0, (1, 1, 1), 4, yield_strain=0.005)["overlay"])
        with tempfile.TemporaryDirectory() as d:
            u = M.physical(65.75, 6.23, 1e-3)
            self.assertAlmostEqual(u["wave_speed_m_s"], (65.75e9 / 6230) ** 0.5)
            g = M.build("gyroid", "network", 0.5, (1, 1, 1), 6, periodic=True, nu=0.37)
            m = M.write(g, os.path.join(d, "a"), erate=1e-4, strain=0.01, units=u)
            run = read(os.path.join(d, "a", "in.compress"))
            self.assertIn("volume/factor yes", run)
            self.assertIn("fix             def all deform 1 z erate -${erate} remap x", run)
            self.assertIn("press/berendsen x 0.0 0.0 2.0 y 0.0 0.0 2.0", run)
            self.assertAlmostEqual(m["erate_per_s"], 1e-4 / u["tau_s"])
            k1 = g["k"][0]
            self.assertAlmostEqual(g["av"][0], M.nu_coefficients(0.37)[0] * k1 * g["a"] / 2**0.5)
            pl = M.build("solid", "solid", 1.0, (1, 1, 1), 4, yield_strain=0.005)
            M.write(pl, os.path.join(d, "b"), erate=1e-3, strain=0.01)
            run = read(os.path.join(d, "b", "in.compress"))
            self.assertIn("bond_style      bpm/spring/plastic break no smooth no", run)
            self.assertIn(" 0.005       # first neighbours", run)
            self.assertIn("neigh_modify    every 1 delay 0 check yes", run)
            M.write(hp, os.path.join(d, "c"), erate=2e-4, strain=0.01)
            run = read(os.path.join(d, "c", "in.compress"))
            self.assertIn("bond_style      hybrid bpm/spring/plastic break no smooth no "
                          "bpm/spring break no smooth no volume/factor yes", run)
            self.assertIn("neigh_modify    once yes", run)
            self.assertIn("# first neighbours, non-yielding", run)
            self.assertEqual(len(read(os.path.join(d, "c", "tpms.data")).split("Bonds")[1].split()) // 4,
                             2 * sum(len(b) for b in hp["bonds"]))
        # the offset moves the TPMS pattern relative to the block faces
        g0 = M.build("neovius", "network", 0.4, (2, 2, 2), 8)
        g1 = M.build("neovius", "network", 0.4, (2, 2, 2), 8, offset=(0.5, 0.5, 0.5))
        self.assertNotEqual(g0["grips"], g1["grips"])


@unittest.skipUnless(importlib.util.find_spec("scipy"), "needs SciPy")
class TestMesoGeometry(unittest.TestCase):
    """meso_geometry.py: voxel (µCT) import and defect generators."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        import meso_tpms, meso_geometry
        cls.M, cls.G = meso_tpms, meso_geometry

    def test_rcp_packing(self):
        """--packing rcp: FCC number density, no overlaps left, isotropic bond network with the affine
        stiffness of FCC (sum k r0^2 / 15V per unit shear modulus, times RCP_FIT)."""
        s = self.M.build("solid", "solid", 1.0, (1, 1, 1), 6, periodic=True, packing="rcp", packing_seed=3)
        self.assertEqual(len(s["pos"]), 4 * 6**3)
        self.assertEqual(len(s["bonds"]), self.M.RCP_BINS)
        from scipy.spatial import cKDTree
        t = cKDTree(s["pos"], boxsize=(1, 1, 1))
        self.assertLess(t.query(s["pos"], 2)[0][:, 1].min(), 1.0)
        self.assertGreater(t.query(s["pos"], 2)[0][:, 1].min(), 0.98 * s["contact"])
        pairs = np.vstack(s["bonds"])
        d = s["pos"][pairs[:, 0]] - s["pos"][pairs[:, 1]]
        d -= np.round(d)
        n = d / np.linalg.norm(d, axis=1)[:, None]
        self.assertLess(np.abs((n**2).mean(0) - 1 / 3).max(), 0.02)      # no preferred direction
        mu = s["k"][0] * np.sum(d**2) / 15 / self.M.RCP_FIT
        self.assertAlmostEqual(mu, 0.4, places=2)                         # E = 2.5 mu = 1 (nu 0.25)
        self.assertEqual(s["packing_seed"], 3)

    def test_shell_packing(self):
        """--packing shell: a constant-thickness gyroid sheet (thickness from the density), particles at the
        FCC number density, all centres within t/2 - d/2 of the midsurface, no overlaps; --wall constant
        cuts FCC sites by the same sheet at the target density."""
        M = self.M
        ms = M.MidSurface("gyroid")
        s0, n0 = ms(ms.P[:50] + 0.03 * ms.n[:50])
        np.testing.assert_allclose(np.abs(s0), 0.03, atol=2e-3)          # distance along the normal
        s = M.build("gyroid", "sheet", 0.5, (1, 1, 1), 6, periodic=True, packing="shell", packing_seed=1)
        self.assertEqual(s["wall"], "constant")
        self.assertEqual(len(s["pos"]), round(4 * 6**3 * 0.5))
        sd = np.abs(ms(s["pos"])[0])
        self.assertLess(sd.max(), s["wall_thickness"] / 2 - s["contact"] / 2 + 0.01 * s["contact"])
        from scipy.spatial import cKDTree
        self.assertGreater(cKDTree(s["pos"], boxsize=(1, 1, 1)).query(s["pos"], 2)[0][:, 1].min(),
                           0.98 * s["contact"])
        f = M.build("gyroid", "sheet", 0.5, (1, 1, 1), 8, periodic=True, wall="constant")
        self.assertAlmostEqual(f["density"], 0.5, delta=0.005)
        self.assertAlmostEqual(f["wall_thickness"], ms.thickness(0.5), delta=0.01)
        with self.assertRaises(ValueError):
            M.build("gyroid", "network", 0.5, (1, 1, 1), 6, periodic=True, packing="shell")

    def test_poly_packing(self):
        """--poly: lognormal diameters (relative SD), no pair closer than its mean diameter, denser than equal
        spheres; bonds within RCP_CUTOFF x the pair's mean diameter."""
        M = self.M
        x, d = M.rcp_sites(np.ones(3), 500, seed=2, poly=0.3)
        self.assertEqual(d.shape, (500,))
        self.assertAlmostEqual(d.std() / d.mean(), 0.3, delta=0.05)
        from scipy.spatial import cKDTree
        pp = cKDTree(x, boxsize=1.0).query_pairs(d.max(), output_type="ndarray")
        r = x[pp[:, 0]] - x[pp[:, 1]]
        r = np.linalg.norm(r - np.round(r), axis=1)
        self.assertGreater((r / ((d[pp[:, 0]] + d[pp[:, 1]]) / 2)).min(), 0.98)
        self.assertGreater(np.sum(np.pi * d**3 / 6), 0.635)
        s = M.build("solid", "solid", 1.0, (1, 1, 1), 5, periodic=True, packing="rcp", poly=0.3)
        self.assertEqual(s["poly"], 0.3)
        self.assertAlmostEqual(s["contact"], d.mean(), delta=0.1 * d.mean() + 0.02)
        with self.assertRaises(ValueError):
            M.build("solid", "solid", 1.0, (1, 1, 1), 5, periodic=True, poly=0.3)

    def test_relax_stage(self):
        """--relax: a damped zero-strain stage before loading (periodic: box at zero stress on x, y, z), with
        the relaxed box handed to in.resume through relax.vars; off by default (inputs unchanged)."""
        import tempfile
        M = self.M
        s = M.build("solid", "solid", 1.0, (1, 1, 1), 4, periodic=True, yield_strain=0.006, hardening=0.01)
        with tempfile.TemporaryDirectory() as d:
            M.write(s, d, 1e-4, 0.01, checkpoint=0.005, rebuild=True)
            plain = open(os.path.join(d, "in.compress")).read()
            M.write(s, d, 1e-4, 0.01, checkpoint=0.005, rebuild=True, relax=20)
            txt = open(os.path.join(d, "in.compress")).read()
            res = open(os.path.join(d, "in.resume")).read()
            meta = json.load(open(os.path.join(d, "meso.json")))
        self.assertNotIn("relaxation", plain)
        self.assertIn("fix             rbar all press/berendsen aniso 0.0 0.0 2.0", txt)
        self.assertLess(txt.index("reset_timestep  0"), txt.index("fix             def all deform"))
        self.assertIn('"variable lz0 equal $(lz)" append relax.vars', txt)
        self.assertIn("include         relax.vars", res)
        self.assertNotIn("variable        lz0 equal 1", res)
        self.assertNotIn("rvis", res)
        self.assertEqual(meta["relax"], 20)

    def test_fatigue_input(self):
        """--fatigue: in.fatigue with the stress-controlled loop (deform direction flipped by fix halt at
        sigma_max / sigma_min), the fatigue/damage keyword on the plastic substyle only, the analysis of a
        synthetic run; monotonic inputs unchanged; bad combinations refused."""
        import tempfile
        import meso_fatigue as MF
        M = self.M
        s = M.build("solid", "solid", 1.0, (1, 1, 1), 4, periodic=True, yield_strain=0.006, hardening=0.01,
                    break_strain=0.1, break_tension_only=True)
        fat = dict(smax=0.004, r=0.1, cycles=3, max_strain=0.14, dump="peak", damage=["cm", 0.3, 2])
        with tempfile.TemporaryDirectory() as d:
            M.write(s, d, 1e-3, 0.01, rebuild=True)
            mono = open(os.path.join(d, "in.compress")).read()
            os.remove(os.path.join(d, "in.compress"))
            M.write(s, d, 1e-3, 0.01, rebuild=True, fatigue=fat)
            self.assertFalse(os.path.exists(os.path.join(d, "in.compress")))
            txt = open(os.path.join(d, "in.fatigue")).read()
            meta = json.load(open(os.path.join(d, "meso.json")))
            # a synthetic 2-cycle run: E = 1, peak 0.004, valley 0.0004
            ss = [[0, 0, 0], [10, 0.001, 0.001], [20, 0.004, 0.004], [30, 0.0046, 0.004], [40, 0.002, 0.0004],
                  [50, 0.0048, 0.004], [60, 0.0022, 0.0004]]
            with open(os.path.join(d, "stress_strain.txt"), "w") as f:
                f.write("# x\n# step strain stress\n" + "".join(f"{a} {b} {c} 0 1 0 1 0 0\n" for a, b, c in ss))
            nb = 2 * meta["n_bonds"]
            with open(os.path.join(d, "cycles.txt"), "w") as f:
                f.write(f"# head\n1 peak 30 0.0046 0.004 0 {nb} 0 0\n1 valley 40 0.002 0.0004 0 {nb} 0.1 1\n"
                        f"2 peak 50 0.0048 0.004 0 {nb} 0.1 1\n2 valley 60 0.0022 0.0004 0 {nb - 4} 0.2 2\n")
            _, rows, nf = MF.read_cycles(d)
        self.assertNotIn("fatigue/damage", mono)
        bs = [l for l in txt.splitlines() if l.startswith("bond_style")][0]
        self.assertIn("bpm/spring/plastic break/compression no fatigue/damage cm 0.3 2 bpm/spring", bs)
        self.assertEqual(bs.count("fatigue/damage"), 1)
        self.assertNotIn("erate -${erate} remap x", txt)              # no monotonic deform
        self.assertIn("fix             hhi all halt 10 v_stress >= ${smax} error continue", txt)
        self.assertIn("fix             hlo all halt 10 v_stress <= ${smin} error continue", txt)
        self.assertIn("variable        smin equal 0.0004", txt)
        self.assertIn("variable        c loop 3", txt)
        self.assertIn("compute         dmax all reduce max c_bdmg inputs local", txt)
        self.assertEqual(meta["fatigue"]["damage"], ["cm", 0.3, 2])
        self.assertEqual([r["cycle"] for r in rows], [1, 2])
        self.assertIsNone(nf)
        self.assertAlmostEqual(rows[1]["ratchet"], 0.0002)
        self.assertAlmostEqual(rows[0]["E_unl"], 0.0036 / 0.0026)
        self.assertAlmostEqual(rows[0]["deps_p"], 0.0026 - 0.0036)    # E0 = 1 from the first loading
        self.assertEqual(rows[1]["broken_bonds"], 4)
        self.assertAlmostEqual(rows[1]["D_max"], 0.1)
        # R < 0: fully reversed, tension collapse check; refused combinations
        rev = MF.loop_input(0.004, -1, 5, 0.14, 1e-3, 10, 100)
        self.assertIn("v_strn <= -0.14", rev)
        self.assertIn("COLLAPSE (tension)", rev)
        self.assertEqual(MF.damage_keyword(["pcum", 1, 1, 0.005]), " fatigue/damage pcum 1 1 0.005")
        for bad in (["cm", 0.3], ["cm", 0, 2], ["pcum", 1, 1], ["x", 1, 2]):
            with self.assertRaises(ValueError):
                MF.damage_keyword(bad)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                M.write(s, d, 1e-3, 0.01, rebuild=False, fatigue=fat)          # damage needs --rebuild
            with self.assertRaises(ValueError):
                M.write(s, d, 1e-3, 0.01, rebuild=True, tension=True, fatigue=fat)
            el = M.build("solid", "solid", 1.0, (1, 1, 1), 4, periodic=True)
            with self.assertRaises(ValueError):
                M.write(el, d, 1e-3, 0.01, rebuild=True, fatigue=fat)          # damage needs plastic bonds
            M.write(el, d, 1e-3, 0.01, rebuild=True, fatigue=dict(fat, damage=None))
            self.assertIn("break no smooth no", open(os.path.join(d, "in.fatigue")).read())

    def test_calibrate_cm_fit(self):
        """examples/fatigue/calibrate_cm.py: the Coffin-Manson fit recovers eps_f' and c exactly from
        lives that follow the law; runouts are not fitted; fewer than two lives give no fit."""
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "fatigue")
        spec = importlib.util.spec_from_file_location("calibrate_cm", os.path.join(here, "calibrate_cm.py"))
        cal = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cal)
        ef, c = 0.3, -0.5
        rows = [dict(deps_p=d, N_f=0.5 * (d / (2 * ef)) ** (1 / c)) for d in (0.01, 0.02, 0.04)]
        rows.append(dict(deps_p=0.005, N_f=None))
        a, b = cal.fit(rows)
        self.assertAlmostEqual(a, ef, places=9)
        self.assertAlmostEqual(b, c, places=9)
        self.assertIsNone(cal.fit(rows[:1] + rows[3:]))

    def test_long_runs_breaks(self):
        """examples/fatigue/plot_long_runs.py: peak rows are read with and without damage columns,
        valleys are skipped, and bond breaks are the drops in bond count between peaks."""
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "fatigue")
        spec = importlib.util.spec_from_file_location("plot_long_runs", os.path.join(here, "plot_long_runs.py"))
        lr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lr)
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "cycles.txt"), "w") as f:
                f.write("# cycle half step strain stress(E_s) lateral_strain bonds D_max D_sum\n"
                        "1 peak 10 0.06 4e-4 0.02 100 0.1 1\n1 valley 20 0.05 4e-5 0.02 100 0.1 1\n"
                        "2 peak 30 0.07 4e-4 0.02 98 0.2 2\n3 peak 50 0.08 4e-4 0.02 98 0.3 3\n"
                        "4 peak 70 0.14 4e-4 0.03 95 0.4 4\n")
            rows = lr.read_peaks(d)
            self.assertEqual([r["cycle"] for r in rows], [1, 2, 3, 4])
            self.assertEqual(rows[2]["D_max"], 0.3)
            self.assertEqual(lr.breaks(rows), [(2, 2), (4, 3)])
            with open(os.path.join(d, "cycles.txt"), "w") as f:
                f.write("# cycle half step strain stress(E_s) lateral_strain bonds\n1 peak 10 0.06 4e-4 0.02 100\n")
            self.assertIsNone(lr.read_peaks(d)[0]["D_max"])

    def test_fcc_sites_anisotropic(self):
        cube = self.M.fcc_sites(5)
        cube = cube[np.all(cube < [3, 5, 4], axis=1)]
        np.testing.assert_array_equal(self.M.fcc_sites((3, 5, 4)), cube)

    def test_voxel_round_trip(self):
        G, M = self.G, self.M
        img = G.voxelize_tpms("gyroid", "network", 0.4, (1, 1, 1), 1 / 100)
        self.assertEqual(img.shape, (100, 100, 100))
        design = M.build("gyroid", "network", 0.4, (1, 1, 1), 12)
        scan = M.build(res=12, voxels=dict(img=img, voxel_size=1 / 100))
        self.assertEqual(scan["surface"], "voxels")
        a = {tuple(np.round(p, 6)) for p in design["pos"]}
        b = {tuple(np.round(p, 6)) for p in scan["pos"]}
        self.assertGreater(len(a & b) / len(a | b), 0.98)
        # grey, blurred and noisy image: Otsu's threshold still recovers the solid
        grey = G.voxelize_tpms("gyroid", "network", 0.4, (1, 1, 1), 1 / 50, blur=1.0, noise=0.1)
        sites = M.fcc_sites(12) / 12 + 1 / 48
        m, thr = G.voxel_solid(grey, sites, 1 / 50)
        self.assertTrue(60 < thr < 200, thr)
        self.assertLess(abs(m.mean() - 0.4), 0.03)
        with self.assertRaises(ValueError):
            M.build(res=12, periodic=True, voxels=dict(img=img, voxel_size=1 / 100))

    def test_file_formats(self):
        G = self.G
        img = (np.arange(4 * 5 * 6).reshape(4, 5, 6) % 251).astype(np.uint8)     # stored z, y, x
        with tempfile.TemporaryDirectory() as d:
            np.save(os.path.join(d, "a.npy"), img)
            np.savez(os.path.join(d, "a.npz"), img)
            img.tofile(os.path.join(d, "a.raw"))
            for f, kw in (("a.npy", {}), ("a.npz", {}), ("a.raw", dict(raw_shape=(4, 5, 6)))):
                np.testing.assert_array_equal(G.load_voxels(os.path.join(d, f), **kw), img.transpose(2, 1, 0))
            np.testing.assert_array_equal(G.load_voxels(os.path.join(d, "a.npy"), order="xyz"), img)
            if importlib.util.find_spec("PIL"):
                from PIL import Image
                pages = [Image.fromarray(s) for s in img]
                pages[0].save(os.path.join(d, "a.tif"), save_all=True, append_images=pages[1:])
                np.testing.assert_array_equal(G.load_voxels(os.path.join(d, "a.tif")), img.transpose(2, 1, 0))
            with self.assertRaises(ValueError):
                G.load_voxels(os.path.join(d, "a.raw"))

    def test_surface_defects(self):
        G = self.G
        a = 1 / 16
        pos = self.M.fcc_sites(16) * a + a / 4
        f = core.SURFACES["gyroid"](*(2 * np.pi * pos.T))
        solid = core.solid_mask(f, "network", core.level_for_density(f, "network", 0.4))
        np.testing.assert_array_equal(G.surface_defects(pos, solid, a, (1, 1, 1)), solid)
        n = [G.surface_defects(pos, solid, a, (1, 1, 1), thickness=t).sum() for t in (-0.06, 0.0, 0.06)]
        self.assertTrue(n[0] < solid.sum() == n[1] < n[2], n)
        box = np.ones(3)
        r1 = G.surface_defects(pos, solid, a, box, roughness=0.05, corr=0.1, seed=4, box=box)
        r2 = G.surface_defects(pos, solid, a, box, roughness=0.05, corr=0.1, seed=4, box=box)
        np.testing.assert_array_equal(r1, r2)
        changed = r1 != solid
        self.assertTrue(0.02 < changed.mean() < 0.3, changed.mean())
        # only sites near the surface change
        d = G.signed_distance(pos, solid, a, box=box)
        self.assertLess(np.abs(d[changed]).max(), 0.05 * 4 + a)

    def test_pores_and_powder(self):
        G, M = self.G, self.M
        s = M.build("primitive", "network", 0.5, (1, 1, 1), 16, periodic=True,
                    defects=dict(porosity=0.05, pore_radius=0.08, powder=0.04, powder_radius=0.07, seed=1))
        d = s["defects"]
        self.assertAlmostEqual(d["porosity_achieved"], 0.05, delta=0.01)
        self.assertAlmostEqual(d["powder_achieved"], 0.04, delta=0.01)
        self.assertGreater(d["pores"], 3)
        self.assertGreater(d["powder_particles"], 3)
        # a fully solid reference is never given defects
        self.assertIsNone(M.build("solid", "solid", 1.0, (1, 1, 1), 6, defects=dict(porosity=0.1))["defects"])

    def test_cli(self):
        import subprocess
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        with tempfile.TemporaryDirectory() as d:
            run = lambda *a: subprocess.run([sys.executable, os.path.join(root, "meso_tpms.py"), *a],
                                            capture_output=True, text=True, check=True).stdout
            run("voxelize", "--surface", "primitive", "--density", "0.5", "--cells", "1", "--voxel-size", "25",
                "--blur", "0.7", "--out", os.path.join(d, "p.tif"))
            out = run("build", "--voxels", os.path.join(d, "p.tif"), "--voxel-size", "25", "--res", "10",
                      "--porosity", "0.03", "--pore-radius", "120", "--out", os.path.join(d, "run"))
            self.assertIn("defects:", out)
            meta = json.load(open(os.path.join(d, "run", "meso.json")))
            self.assertEqual(meta["voxels"]["shape"], [40, 40, 40])
            self.assertAlmostEqual(meta["voxels"]["voxel_size"], 0.025)
            self.assertAlmostEqual(meta["defects"]["pore_radius"], 0.12)
            self.assertAlmostEqual(meta["density"], 0.5 * 0.97, delta=0.03)


class TestMesoPredict(unittest.TestCase):
    """examples/meso_predict.py: lattice curve of a new alloy from a reference K."""

    def test_constant_knockdown_is_recovered(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
        import meso_predict as P

        def bilinear(e, E, sy, H):
            return np.where(e < sy / E, E * e, sy + H * (e - sy / E))
        e = np.linspace(0, 0.15, 1501)
        with tempfile.TemporaryDirectory() as d:
            for name, s in (("solid", bilinear(e, 1.0, 0.01, 0.04)), ("lat", 0.2 * bilinear(e, 1.0, 0.01, 0.04))):
                os.makedirs(os.path.join(d, name))
                np.savetxt(os.path.join(d, name, "stress_strain.txt"),
                           np.c_[np.arange(len(e)), e, s, 0 * e, 0 * e, 0 * e], header="step strain stress")
            # a measured curve in MPa with a lower yield (and a header line): K is applied at the same eps/eps_y
            new = bilinear(e, 65750.0, 400.0, 2500.0)
            csv = os.path.join(d, "alloy.csv")
            np.savetxt(csv, np.c_[e, new], delimiter=",", header="strain,stress_MPa", comments="")
            K = P.knockdown(os.path.join(d, "lat"), os.path.join(d, "solid"))
            np.testing.assert_allclose(K[1], 0.2, rtol=1e-9)
            pred = P.predict(K, *P.curve(csv))
            ok = np.isfinite(pred)
            self.assertTrue(0.5 < ok.mean() < 0.7)                  # K reaches x = 15 only: e <= 15 eps_y,new
            np.testing.assert_allclose(pred[ok], 0.2 * new[ok], rtol=1e-9)
            sy, E = P.yield_point(*P.curve(csv))
            self.assertAlmostEqual(E, 65750.0, delta=1.0)
            self.assertAlmostEqual(sy, 400.0 + 2500 * 0.002 * 65750 / (65750 - 2500), delta=5.0)
            out = os.path.join(d, "pred.csv")
            P.main([os.path.join(d, "lat"), os.path.join(d, "solid"), "--alloy", csv, "--out", out])
            self.assertTrue(os.path.getsize(out) > 100)
            K2 = P.knockdown(P.curve(os.path.join(d, "lat")), P.curve(os.path.join(d, "solid")))   # arrays too
            np.testing.assert_allclose(K2[1], K[1])

    def test_tension_mode(self):
        import meso_tpms as M
        with tempfile.TemporaryDirectory() as d:
            s = M.build("solid", "solid", 1.0, [1, 1, 1], 4, periodic=True, break_strain=0.1)
            M.write(s, os.path.join(d, "t"), 1e-4, 0.1, tension=True)
            txt = open(os.path.join(d, "t", "in.compress")).read()
            self.assertIn("deform 1 z erate ${erate} remap", txt)
            self.assertIn("stress equal -c_pv[3]", txt)
            self.assertTrue(json.load(open(os.path.join(d, "t", "meso.json")))["tension"])
            M.write(s, os.path.join(d, "c"), 1e-4, 0.1)
            self.assertIn("erate -${erate}", open(os.path.join(d, "c", "in.compress")).read())
            b = M.build("solid", "solid", 1.0, [1, 1, 1], 4)
            with self.assertRaises(ValueError):
                M.write(b, os.path.join(d, "b"), 1e-4, 0.1, tension=True)

    def test_break_tension_only(self):
        import meso_tpms as M
        style = lambda s, d: next(l for l in open(os.path.join(d, "in.compress")) if l.startswith("bond_style"))
        with tempfile.TemporaryDirectory() as d:
            kw = dict(periodic=True, yield_strain=0.01, hardening=0.03)
            s = M.build("solid", "solid", 1.0, [1, 1, 1], 4, break_strain=0.125, break_tension_only=True, **kw)
            M.write(s, os.path.join(d, "t"), 1e-3, 0.04)
            line = style(s, os.path.join(d, "t"))
            self.assertEqual(line.count("break/compression no"), 2)          # both hybrid substyles
            self.assertTrue(json.load(open(os.path.join(d, "t", "meso.json")))["break_tension_only"])
            s = M.build("solid", "solid", 1.0, [1, 1, 1], 4, break_strain=0.125, **kw)
            M.write(s, os.path.join(d, "b"), 1e-3, 0.04)
            self.assertNotIn("break/compression", style(s, os.path.join(d, "b")))   # default: upstream behaviour
            s = M.build("solid", "solid", 1.0, [1, 1, 1], 4, break_tension_only=True, **kw)  # no breaking
            M.write(s, os.path.join(d, "n"), 1e-3, 0.04)
            self.assertNotIn("break/compression", style(s, os.path.join(d, "n")))

    def test_break_triax(self):
        import meso_tpms as M
        style = lambda d: next(l for l in open(os.path.join(d, "in.compress")) if l.startswith("bond_style"))
        with tempfile.TemporaryDirectory() as d:
            kw = dict(periodic=True, yield_strain=0.01, hardening=0.03, break_strain=0.125, break_tension_only=True)
            s = M.build("solid", "solid", 1.0, [1, 1, 1], 4, nu=0.34, break_triax=(4.0, 0.02), **kw)
            M.write(s, os.path.join(d, "t"), 1e-3, 0.04)
            line = style(os.path.join(d, "t"))
            self.assertEqual(line.count("break/triax 4 0.02"), 2)             # both hybrid substyles
            self.assertIn("volume/factor yes", line)
            self.assertEqual(json.load(open(os.path.join(d, "t", "meso.json")))["break_triax"], [4.0, 0.02])
            s = M.build("solid", "solid", 1.0, [1, 1, 1], 4, break_triax=(4.0, 0.02), **kw)   # nu 0.25: no volume term
            with self.assertRaises(ValueError):
                M.write(s, os.path.join(d, "x"), 1e-3, 0.04)
            kw["break_strain"] = 0.0                                          # no breaking: keyword dropped
            s = M.build("solid", "solid", 1.0, [1, 1, 1], 4, nu=0.34, break_triax=(4.0, 0.02), **kw)
            M.write(s, os.path.join(d, "n"), 1e-3, 0.04)
            self.assertNotIn("break/triax", style(os.path.join(d, "n")))

    def test_friction(self):
        import meso_tpms as M
        with tempfile.TemporaryDirectory() as d:
            s = M.build("solid", "solid", 1.0, [1, 1, 1], 4, periodic=True, yield_strain=0.01, hardening=0.03,
                        break_strain=0.125, break_tension_only=True)
            with self.assertRaises(ValueError):
                M.write(s, os.path.join(d, "x"), 1e-3, 0.04, friction=0.5)         # needs rebuild
            M.write(s, os.path.join(d, "f"), 1e-3, 0.04, rebuild=True, checkpoint=0.01, friction=0.5)
            inp = open(os.path.join(d, "f", "in.compress")).read()
            self.assertIn("atom_style      bpm/sphere", inp)
            self.assertIn("pair_style      granular", inp)
            self.assertIn("tangential linear_history", inp)
            self.assertIn("fix             int all nve/sphere", inp)
            self.assertIn("nve/sphere", open(os.path.join(d, "f", "in.resume")).read())
            data = open(os.path.join(d, "f", "tpms.data")).read()
            self.assertNotIn("Masses", data)
            first = data.split("Atoms # bpm/sphere\n\n")[1].splitlines()[0].split()
            dia, dens = float(first[3]), float(first[4])
            self.assertAlmostEqual(dens * np.pi / 6 * dia**3, s["m"], places=10)  # same particle mass
            self.assertAlmostEqual(dia, s["a"] / np.sqrt(2), places=7)
            self.assertEqual(json.load(open(os.path.join(d, "f", "meso.json")))["friction"], 0.5)
            M.write(s, os.path.join(d, "n"), 1e-3, 0.04, rebuild=True)
            self.assertIn("pair_style      bpm/spring", open(os.path.join(d, "n", "in.compress")).read())

    def test_density_scatter(self):
        import meso_tpms as M
        kw = dict(periodic=True)
        u = M.build("gyroid", "sheet", 0.45, [2, 2, 2], 8, **kw)
        for L in (0.5, 1.0, 3.0):                      # long lengths: the field's mean must not swamp it
            s = M.build("gyroid", "sheet", 0.45, [2, 2, 2], 8, density_scatter=0.1, scatter_length=L,
                        scatter_seed=1, **kw)
            d = s["density_scatter"]
            self.assertAlmostEqual(s["density"], u["density"], delta=0.002)         # mean density kept
            self.assertAlmostEqual(d["cell_density_mean"], 0.45, delta=0.003)
            self.assertGreater(d["cell_density_sd"], 0.005)
            self.assertLess(d["cell_density_sd"], 0.1 * 0.45 * 1.2)                 # per-cell <= pointwise
        self.assertIsNone(u["density_scatter"])
        a = M.build("gyroid", "sheet", 0.45, [2, 2, 2], 8, density_scatter=0.1, scatter_seed=1, **kw)
        b = M.build("gyroid", "sheet", 0.45, [2, 2, 2], 8, density_scatter=0.1, scatter_seed=2, **kw)
        self.assertNotEqual(a["density_scatter"]["cell_density_sd"], b["density_scatter"]["cell_density_sd"])

    def test_rebuild_checkpoint_resume(self):
        import meso_tpms as M
        with tempfile.TemporaryDirectory() as d:
            s = M.build("solid", "solid", 1.0, [1, 1, 1], 4, periodic=True, yield_strain=0.01, hardening=0.03)
            M.write(s, os.path.join(d, "o"), 1e-3, 0.04)                     # hybrid: lists built once
            self.assertIn("neigh_modify    once yes", open(os.path.join(d, "o", "in.compress")).read())
            with self.assertRaises(ValueError):                              # restarts need rebuilds
                M.write(s, os.path.join(d, "x"), 1e-3, 0.04, checkpoint=0.01)
            m = M.write(s, os.path.join(d, "r"), 1e-3, 0.04, checkpoint=0.01, rebuild=True)
            txt = open(os.path.join(d, "r", "in.compress")).read()
            self.assertIn("neigh_modify    every 1 delay 0 check yes", txt)
            self.assertIn(f"restart         {m['checkpoint_steps']} restart.*", txt)
            res = open(os.path.join(d, "r", "in.resume")).read()
            self.assertIn("read_restart", res)
            self.assertNotIn("read_data", res)
            self.assertEqual(res.count("bond_coeff"), txt.count("bond_coeff"))   # bpm/spring coeffs not in restarts
            self.assertIn("append stress_strain.txt", res)
            self.assertIn("run             ${nsteps} upto", res)
            # a resumed run keeps writing checkpoints, so a second interruption does not lose its progress
            self.assertIn(f"restart         {m['checkpoint_steps']} restart.*", res)
            self.assertLess(res.index("restart         "), res.index("run             ${nsteps} upto"))
            # trim_outputs drops rows and dump frames at or after the checkpoint step
            with open(os.path.join(d, "r", "stress_strain.txt"), "w") as f:
                f.write("# h\n# step strain\n0 0\n100 0.1\n200 0.2\n300 0.3\n")
            with open(os.path.join(d, "r", "tpms.dump"), "w") as f:
                for st in (0, 200, 400):
                    f.write(f"ITEM: TIMESTEP\n{st}\nITEM: NUMBER OF ATOMS\n1\nITEM: ATOMS id\n1\n")
            # finite block: start-up values go through resume.vars; groups come with the restart
            fb = M.build("primitive", "sheet", 0.4, [1, 1, 1], 4, yield_strain=0.01, hardening=0.03)
            M.write(fb, os.path.join(d, "f"), 1e-3, 0.04, checkpoint=0.01, rebuild=True)
            fin = open(os.path.join(d, "f", "in.compress")).read()
            fres = open(os.path.join(d, "f", "in.resume")).read()
            self.assertIn('print           "variable Lg equal ${Lg}" file resume.vars', fin)
            self.assertIn("include         resume.vars", fres)
            for gone in ("velocity", "run             0 post no", "region", "group", "variable        Lg"):
                self.assertNotIn(gone, fres)
            self.assertLess(fres.index("include         resume.vars"), fres.index("variable        vpush"))
            M.trim_outputs(os.path.join(d, "r"), 200)
            rows = [l for l in open(os.path.join(d, "r", "stress_strain.txt")) if not l.startswith("#")]
            self.assertEqual([r.split()[0] for r in rows], ["0", "100"])
            self.assertEqual(open(os.path.join(d, "r", "tpms.dump")).read().count("ITEM: TIMESTEP"), 1)


class TestConfig(unittest.TestCase):
    def test_json_and_cli(self):
        cfg = core.Config(pair="eam", potential="x.eam.alloy", elements=["Fe", "Ni"],
                          composition=[0.6, 0.4], lattice="bcc", density=0.3, crush=True)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.json")
            cfg.to_json(p)
            self.assertEqual(core.Config.from_json(p), cfg)
        cli = cfg.to_cli()
        for frag in ("--lattice bcc", "--density 0.3", "--crush", "--composition 0.6 0.4"):
            self.assertIn(frag, cli)

    def test_tension_stage(self):
        tmp = tempfile.mkdtemp()
        try:
            pot = os.path.join(tmp, "AB.eam.alloy")
            synthetic_setfl(pot)
            cfg = core.Config(pair="eam", potential=pot, elements=["A", "B"], a0=3.6, n=2,
                              cells=4, crush=True, load="tension", crush_axis="x",
                              crush_strain=0.01, strain_rate=5e-5, outdir=tmp)
            s = core.run_pipeline(cfg, core.Session(log=lambda *_: None))
            run = read(os.path.join(tmp, s["run_input"]))
            self.assertIn("variable       strain equal (lx-v_l0)/v_l0", run)
            self.assertIn("variable       stress equal -c_prs[1]*1.0e-4", run)
            self.assertIn("deform 1 x erate 5e-05 remap", run)
            self.assertIn("y 0 0", run)
            self.assertEqual(s["compression_steps"], round(0.01 / (5e-5 * 2 * 0.001)))
            self.assertIn("dump_modify    1 every 10000 ", run)       # 100,000 steps / 10
            self.assertIn("fix            br all box/relax aniso 0.0", run)
            self.assertIn("--load tension", cfg.to_cli())
        finally:
            shutil.rmtree(tmp)

    def test_anneal_stage(self):
        tmp = tempfile.mkdtemp()
        try:
            pot = os.path.join(tmp, "AB.eam.alloy")
            synthetic_setfl(pot)
            cfg = core.Config(pair="eam", potential=pot, elements=["A", "B"], a0=3.6, n=2,
                              cells=4, anneal_temp=900, anneal_times=[5, 10, 0], outdir=tmp)
            s = core.run_pipeline(cfg, core.Session(log=lambda *_: None))
            run = read(os.path.join(tmp, s["run_input"]))
            # CG: temperatures x n^3 = 8, physical ps -> n*t/dt = t/dt_aa steps
            self.assertIn("npt temp 2400.0 7200.0", run)
            self.assertIn("npt temp 7200.0 7200.0", run)
            self.assertNotIn("# cool", run)                              # zero-length stage
            self.assertEqual(s["anneal_steps"], [5000, 10000, 0])
            self.assertLess(run.index("_annealed.data"), run.index("reset_timestep 0"))
            self.assertIn("--anneal-temp 900", cfg.to_cli())
            off = core.Config(pair="eam", potential=pot, elements=["A", "B"], a0=3.6, n=2,
                              cells=4, outdir=os.path.join(tmp, "off"))
            s2 = core.run_pipeline(off, core.Session(log=lambda *_: None))
            self.assertNotIn("Stage 1b", read(os.path.join(s2["outdir"], s2["run_input"])))
            with self.assertRaises(ValueError):
                core.Config(elements=["A"], anneal_times=[1, 2]).validate()
        finally:
            shutil.rmtree(tmp)

    def test_validation(self):
        with self.assertRaises(ValueError):
            core.Config(elements=["A"], lattice="hcp").validate()
        with self.assertRaises(ValueError):
            core.Config(elements=["A"], phase="sheet", t=0).validate()
        with self.assertRaises(ValueError):
            core.Config(elements=["A"], seed=0).validate()
        with self.assertRaises(ValueError):
            core.Config(elements=["A"], crush=True, crush_strain=1.2).validate()
        with self.assertRaises(ValueError):
            core.Config(elements=["A"], box_nm=-3).validate()


@unittest.skipUnless(LMP, "LAMMPS executable not found")
class TestPipelineLAMMPS(unittest.TestCase):
    """Exact-mapping verification through the full pipeline."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pot = os.path.join(self.tmp, "AB.eam.alloy")
        synthetic_setfl(self.pot)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _run(self, kind, pair="eam", pot=None, **kw):
        cfg = core.Config(pair=pair, potential=pot or self.pot, elements=["A", "B"],
                          lattice=kind, n=3, auto_a0=True, verify=True, cells=6, lmp=LMP,
                          outdir=os.path.join(self.tmp, f"{kind}_{pair}"), crush=True)
        for k, v in kw.items():
            setattr(cfg, k, v)
        out = []
        s = core.run_pipeline(cfg, core.Session(log=out.append))
        self.assertTrue(s["verify"]["passed"], "\n".join(out))
        self.assertLess(s["verify"]["static_dev"], 1e-10)
        self.assertTrue(s["n_beads"] > 0)
        run = read(os.path.join(s["outdir"], s["run_input"]))
        self.assertIn(f"temp {27*300:.1f}", run)
        self.assertIn("equal c_prs[3]*1.0e-4", run)          # compression positive
        self.assertNotIn("-c_prs", run)
        self.assertIn("write_restart", run)
        summ = json.loads(read(os.path.join(s["outdir"], s["prefix"] + "_summary.json")))
        self.assertEqual(summ["lattice"], kind)
        self.assertEqual(summ["type_to_element"], {"1": "A", "2": "B"})
        return s

    def test_fcc(self):
        self._run("fcc")

    def test_bcc_box_nm(self):
        s = self._run("bcc", box_nm=9.0)
        self.assertGreaterEqual(s["box"], 90.0)
        self.assertLess(s["box"] - s["a_cg"], 90.0)

    def test_adp(self):
        pot = os.path.join(self.tmp, "AB.adp")
        synthetic_setfl(pot, adp=True)
        self._run("fcc", pair="adp", pot=pot)

    def test_meam_erose_form_1(self):
        lib = os.path.join(self.tmp, "lib.meam")
        par = os.path.join(self.tmp, "NiW.meam")
        write(lib, MEAM_LIB)
        write(par, "erose_form = 1\nrc = 4.5\nrepuls(1,1) = 0.3\nattrac(1,1) = 0.05\n"
                   "repuls(1,2) = 0.2\nzbl(1,1) = 0\nzbl(1,2) = 0\nzbl(2,2) = 0\n")
        cfg = core.Config(pair="meam", library=lib, params=par, lib_elements=["Ni", "W"],
                          elements=["Ni"], lattice="fcc", n=3, auto_a0=True, verify=True,
                          cells=4, lmp=LMP, outdir=os.path.join(self.tmp, "meam"))
        out = []
        s = core.run_pipeline(cfg, core.Session(log=out.append))
        self.assertTrue(s["verify"]["passed"], "\n".join(out))
        self.assertIsNone(s["verify"]["zbl_effect"])         # ZBL already off in the original

    def test_wrong_rescaling_is_caught(self):
        good = core.write_setfl

        def broken(path, d, n):                               # embedding energy 0.1 % off
            d = dict(d, E=[dict(e, F=e["F"] * 1.001) for e in d["E"]])
            good(path, d, n)
        core.write_setfl = broken
        try:
            cfg = core.Config(pair="eam", potential=self.pot, elements=["A", "B"], n=3,
                              a0=3.6, verify=True, cells=4, lmp=LMP,
                              outdir=os.path.join(self.tmp, "broken"))
            with self.assertRaises(core.VerificationError):
                core.run_pipeline(cfg, core.Session(log=lambda *_: None))
            self.assertFalse(any(f.endswith("_run.in") for f in os.listdir(cfg.outdir)))
        finally:
            core.write_setfl = good


if __name__ == "__main__":
    unittest.main()
