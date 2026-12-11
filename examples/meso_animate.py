#!/usr/bin/env python3
"""Animate a meso_tpms.py compression run: particles coloured by local shear strain, with the
stress-strain curve drawn alongside.

Input is a finished (or still running) run folder written by `meso_tpms.py build`:
  meso.json          model metadata (geometry, lattice spacing a, units)
  tpms.dump          frames, `id type x y z ...` (one every --dump-every strain)
  stress_strain.txt  step, strain, stress (units of E_s)

Local strain: for every particle, the least-squares deformation gradient over its initial
first and second neighbours (within 1.05 a), F = (sum dx dX^T)(sum dX dX^T)^-1. This is the
same estimator as OVITO's atomic strain. From F it takes the Green-Lagrange strain
E = (F^T F - I)/2 and its von Mises shear invariant
eta = sqrt(E_xy^2 + E_xz^2 + E_yz^2 + ((E_xx-E_yy)^2 + (E_yy-E_zz)^2 + (E_zz-E_xx)^2)/6).
For surface particles whose neighbours are nearly planar, a small regularisation
(0.02 a^2 I added to both sums) keeps F defined; interior particles are exact.

    python3 examples/meso_animate.py RUN_DIR                       # RUN_DIR/anim.mp4
    python3 examples/meso_animate.py RUN_DIR --out gyroid --gif    # gyroid.mp4 + gyroid.gif
    python3 examples/meso_animate.py RUN_DIR --cracks              # mark particles that lost bonds

With --cracks (fracture runs, dump column c_nb): particles that have lost bonds since the
first frame are tinted towards a crack colour (violet) by the share of bonds they lost, fully
at a third of them, and the read-out adds the share of bonds broken.

Frames go to OUT_frames/f0000.png ... and are encoded with ffmpeg (mp4, optional gif).
Needs numpy, scipy, matplotlib; ffmpeg for the video (frames are written without it).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

BG, FG, DIM, GRID, ACCENT = "#06222e", "#dff1f7", "#9cb6c0", "#12313d", "#ff5c98"
CMAP = ["#6f97a8", "#bfe0ea", "#ffd166", "#f77f00", "#d62828"]   # low strain steel -> plastic red
GRIP = (0.55, 0.62, 0.66)
CRACK = (0.72, 0.38, 1.00)                                        # particles that lost bonds


def read_frames(path):
    """Yield (step, box (3, 2), columns {name: array}) for each frame of a LAMMPS custom dump."""
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                return
            try:                                                   # last frame may be incomplete
                step = int(f.readline())
                f.readline()
                n = int(f.readline())
                f.readline()
                box = np.array([[float(v) for v in f.readline().split()[:2]] for _ in range(3)])
            except ValueError:
                return
            names = f.readline().split()[2:]
            rows = [f.readline() for _ in range(n)]
            if not names or box.shape != (3, 2) or len(rows[-1].split()) != len(names):
                return
            d = np.loadtxt(rows, ndmin=2)
            yield step, box, {k: d[:, i] for i, k in enumerate(names)}


def neighbour_pairs(X0, a, box=None):
    """Initial neighbour pairs (first and second FCC neighbours, r < 1.05 a)."""
    from scipy.spatial import cKDTree
    if box is not None:
        L = box[:, 1] - box[:, 0]
        return cKDTree(np.mod(X0 - box[:, 0], L), boxsize=L).query_pairs(1.05 * a, output_type="ndarray")
    return cKDTree(X0).query_pairs(1.05 * a, output_type="ndarray")


def local_shear_strain(X0, x, pairs, a, L0=None, L=None):
    """von Mises shear invariant of the per-particle Green-Lagrange strain (see module doc).
    L0, L: box edges of the reference and current frame for periodic runs (minimum image)."""
    i, j = pairs[:, 0], pairs[:, 1]
    dX, dx = X0[j] - X0[i], x[j] - x[i]
    if L0 is not None:
        dX -= L0 * np.round(dX / L0)
        dx -= L * np.round(dx / L)
    A = np.zeros((len(x), 3, 3))
    B = np.zeros((len(x), 3, 3))
    xX, XX = dx[:, :, None] * dX[:, None, :], dX[:, :, None] * dX[:, None, :]
    for idx in (i, j):
        np.add.at(A, idx, xX)
        np.add.at(B, idx, XX)
    # regularise only near-singular neighbourhoods (surface particles), so interior F is exact
    flat = np.linalg.eigvalsh(B)[:, 0] < 0.2 * a * a
    reg = np.where(flat, 0.02 * a * a, 0.0)[:, None, None] * np.eye(3)
    F = (A + reg) @ np.linalg.inv(B + reg)
    E = 0.5 * (np.transpose(F, (0, 2, 1)) @ F - np.eye(3))
    return np.sqrt(E[:, 0, 1] ** 2 + E[:, 0, 2] ** 2 + E[:, 1, 2] ** 2
                   + ((E[:, 0, 0] - E[:, 1, 1]) ** 2 + (E[:, 1, 1] - E[:, 2, 2]) ** 2
                      + (E[:, 2, 2] - E[:, 0, 0]) ** 2) / 6)


def camera(az_deg, el_deg):
    """Orthographic view: rotate about z by the azimuth, tilt by the elevation; z is up on screen.
    Returns R with screen (x, y, depth) = R @ world; larger depth is nearer the viewer."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    return Rx @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) @ Rz


def default_titles(meta):
    if meta.get("surface") == "solid":
        what = "solid block"
    elif meta.get("surface") == "voxels":
        what = f"scanned specimen, ρ {meta.get('density', 0):.2f}"
    else:
        what = f"{meta.get('surface', 'TPMS')} {meta.get('phase', '')}, ρ {meta.get('density', 0):.2f}"
    if meta.get("defects"):
        head, _, rho = what.rpartition(", ")
        what = f"{head} with defects, {rho}"
    cells = meta.get("cells", [])
    title = f"{what}, {' × '.join(f'{c:.3g}' for c in cells)} cells: mesoscale compression"
    parts = [f"bonded-particle model, ν {meta.get('nu', 0.25):g}"]
    if meta.get("yield_strain", 0) > 0:
        parts.append("plastic bonds" + (" with hardening" if meta.get("hardening", 0) > 0 else ""))
    else:
        parts.append("elastic bonds")
    parts.append(f"{meta.get('n_particles', 0):,} particles")
    if meta.get("units"):
        r = meta["erate_per_s"]
        parts.append(f"rate {r:,.0f}" if r >= 100 else f"rate {r:.3g}")
        parts[-1] += f" s⁻¹ for {meta['units']['cell_m'] * 1e3:g} mm cells"
    if meta.get("periodic"):
        parts.append("periodic")
    return title, ", ".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", help="run folder with meso.json, tpms.dump and stress_strain.txt")
    p.add_argument("--out", help="output prefix (default RUN/anim): OUT.mp4, OUT.gif, OUT_frames/")
    p.add_argument("--title", help="title line (default from meso.json)")
    p.add_argument("--subtitle", help="second line (default from meso.json)")
    p.add_argument("--vmax", type=float, default=0.08, help="top of the strain colour scale (0.08)")
    p.add_argument("--az", type=float, default=38, help="camera azimuth, degrees (38)")
    p.add_argument("--el", type=float, default=22, help="camera elevation, degrees (22)")
    p.add_argument("--marker", type=float, default=0.95,
                   help="particle diameter as a fraction of the nearest-neighbour spacing (0.95)")
    p.add_argument("--every", type=int, default=1, help="use every n-th dump frame (1)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = all)")
    p.add_argument("--fps", type=int, default=12, help="video frame rate (12)")
    p.add_argument("--hold", type=float, default=2.0, help="seconds to hold the last frame (2)")
    p.add_argument("--layout", choices=["wide", "portrait"], default="wide",
                   help="wide: 1280 x 720, lattice left, curve right; portrait: 1080 x 1350 (4:5, for "
                        "social-media feeds), lattice on top, curve below, larger text")
    p.add_argument("--size", nargs=2, type=float, help="figure size, inches at 100 dpi (default from --layout)")
    p.add_argument("--no-values", action="store_true",
                   help="hide stress values (axis numbers and read-out): show the curve's shape only")
    p.add_argument("--stress-scale", type=float,
                   help="MPa per unit E_s, for runs without units in meso.json (e.g. the factor that "
                        "examples/validation/ti64_tpms/compare.py rescales the runs by)")
    p.add_argument("--cracks", action="store_true",
                   help="colour particles that lost bonds since the first frame (needs c_nb in the dump)")
    p.add_argument("--gif", action="store_true", help="also write OUT.gif (800 px wide)")
    p.add_argument("--frames-only", action="store_true", help="write the PNG frames, no video")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    meta = json.load(open(os.path.join(a.run, "meso.json")))
    out = a.out or os.path.join(a.run, "anim")
    fdir = out + "_frames"
    os.makedirs(fdir, exist_ok=True)
    for f in os.listdir(fdir):
        if f.startswith("f") and f.endswith(".png"):
            os.remove(os.path.join(fdir, f))
    title, subtitle = default_titles(meta)
    title, subtitle = a.title or title, a.subtitle or subtitle

    units = meta.get("units")
    scale, sunit = (units["E_s_GPa"] * 1000, "MPa") if units else (1.0, "E_s")
    if a.stress_scale:
        scale, sunit = a.stress_scale, "MPa"
    ss = np.loadtxt(os.path.join(a.run, "stress_strain.txt"), comments="#", ndmin=2)
    steps_ss, eps_ss, sig_ss = ss[:, 0], ss[:, 1], ss[:, 2] * scale
    spacing = meta["a"]
    periodic = bool(meta.get("periodic"))

    R = camera(a.az, a.el)
    cmap = colors.LinearSegmentedColormap.from_list("steelheat", CMAP)
    norm = colors.Normalize(0, a.vmax)
    portrait = a.layout == "portrait"
    W, H = a.size or ((10.8, 13.5) if portrait else (12.8, 7.2))
    if portrait:                                        # [left, bottom, width, height] in figure fractions
        box_lat, box_cb, box_ss = [0.02, 0.33, 0.96, 0.52], [0.2, 0.315, 0.6, 0.011], [0.15, 0.06, 0.78, 0.16]
        txt_title = (0.05, 0.965, 21)
        txt_e, txt_s, fs_read, fs_ax = (0.15, 0.245), (0.55, 0.245), 21, 15
        import textwrap
        title = "\n".join(textwrap.wrap(title, 64))
        subtitle = "\n".join(textwrap.wrap(subtitle, 110))
        txt_sub = (0.05, 0.965 - 0.03 * (title.count("\n") + 1) - 0.008, 13)
    else:
        box_lat, box_cb, box_ss = [0.0, 0.02, 0.6, 0.86], [0.08, 0.07, 0.4, 0.018], [0.66, 0.2, 0.31, 0.55]
        txt_title, txt_sub = (0.03, 0.93, 17), (0.03, 0.895, 11)
        txt_e, txt_s, fs_read, fs_ax = (0.66, 0.8), (0.66, 0.76), 16, 12
    if a.cracks:                                        # third read-out line: move the two above it up
        dy = txt_e[1] - txt_s[1]
        if dy:
            txt_b, txt_s, txt_e = txt_s, txt_e, (txt_e[0], txt_e[1] + dy)
        else:                                           # portrait: strain and stress side by side
            txt_b = (txt_e[0], txt_e[1] - 0.03)
            box_ss = [box_ss[0], box_ss[1], box_ss[2], box_ss[3] - 0.03]
    X0 = pairs = None
    k = 0
    for n, (step, box, d) in enumerate(read_frames(os.path.join(a.run, "tpms.dump"))):
        if n % a.every:
            continue
        if a.max_frames and k >= a.max_frames:
            break
        order_id = np.argsort(d["id"])
        x = np.column_stack([d["x"], d["y"], d["z"]])[order_id]
        typ = d["type"][order_id].astype(int)
        L = box[:, 1] - box[:, 0]
        if X0 is None:
            X0, L0 = x.copy(), L.copy()
            pairs = neighbour_pairs(X0, spacing, box if periodic else None)
            c0 = X0.mean(0)
            P0 = (X0 - c0) @ R.T
            lim = np.abs(P0[:, :2]).max(0) * 1.12
            dmin, dptp = P0[:, 2].min(), np.ptp(P0[:, 2])
            if a.cracks:
                if "c_nb" not in d:
                    sys.exit("--cracks needs the c_nb column in tpms.dump")
                nb0 = d["c_nb"][order_id].copy()
        eta = local_shear_strain(X0, x, pairs, spacing, *((L0, L) if periodic else ()))

        P = (x - c0) @ R.T
        order = np.argsort(P[:, 2])                                # painter's order: far first
        col = cmap(norm(eta))[:, :3]
        if a.cracks:
            nb = d["c_nb"][order_id]
            w = np.clip(3 * (1 - nb / np.maximum(nb0, 1)), 0, 1)[:, None]
            col = (1 - w) * col + w * np.array(CRACK)
            lost = 1 - nb.sum() / nb0.sum()
        col[typ != 1] = GRIP
        col *= (0.45 + 0.55 * np.clip((P[:, 2] - dmin) / dptp, 0, 1) ** 1.5)[:, None]
        e_now = float(np.interp(step, steps_ss, eps_ss))
        s_now = float(np.interp(step, steps_ss, sig_ss))

        fig = plt.figure(figsize=(W, H), dpi=100, facecolor=BG)
        ax = fig.add_axes(box_lat)
        ax.set_facecolor(BG)
        ax.set_xlim(-lim[0], lim[0])
        ax.set_ylim(-lim[1], lim[1])
        ax.set_aspect("equal")
        ax.axis("off")
        fig.canvas.draw()
        bb = ax.get_window_extent()
        px = min(bb.width / (2 * lim[0]), bb.height / (2 * lim[1]))   # pixels per length unit
        size = (a.marker * spacing / np.sqrt(2) * px * 72 / fig.dpi) ** 2
        ax.scatter(P[order, 0], P[order, 1], c=col[order], s=size, linewidths=0, rasterized=True)

        fig.text(*txt_title[:2], title, color="white", fontsize=txt_title[2], weight="bold", va="top")
        fig.text(*txt_sub[:2], subtitle, color=DIM, fontsize=txt_sub[2], va="top")
        cax = fig.add_axes(box_cb)
        cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", extend="max")
        cb.set_label("local von Mises shear strain", color=FG, fontsize=fs_ax - 1)
        cb.ax.tick_params(colors=FG, labelsize=fs_ax - 2)
        cb.outline.set_edgecolor("#46606b")
        if a.cracks:
            cb0 = cax.get_position()
            fig.patches.append(plt.Rectangle((cb0.x1 + 0.02, cb0.y0), 0.012 * H / W, cb0.height,
                                             transform=fig.transFigure, color=CRACK))
            fig.text(cb0.x1 + 0.02 + 0.018 * H / W, cb0.y0 + cb0.height / 2, "lost ≥ ⅓ of bonds", color=FG,
                     fontsize=fs_ax - 1, va="center")

        bx = fig.add_axes(box_ss)
        bx.set_facecolor(BG)
        bx.plot(100 * eps_ss, sig_ss, color="#46606b", lw=1.5)
        m = steps_ss <= step
        bx.plot(100 * eps_ss[m], sig_ss[m], color=ACCENT, lw=2.4)
        bx.plot([100 * e_now], [s_now], "o", color=ACCENT, ms=8)
        bx.set_xlim(0, 100 * meta.get("strain", eps_ss.max()))
        bx.set_ylim(min(0, sig_ss.min()), sig_ss.max() * 1.12)
        bx.set_xlabel("strain (%)", color=FG, fontsize=fs_ax)
        bx.set_ylabel("stress" if a.no_values else f"stress ({sunit})", color=FG, fontsize=fs_ax)
        bx.tick_params(colors=FG, labelsize=fs_ax - 2)
        if a.no_values:
            bx.set_yticklabels([])
        for sp in bx.spines.values():
            sp.set_color("#46606b")
        bx.grid(color=GRID, lw=0.6)
        fmt = f"{s_now:5.0f} MPa" if sunit == "MPa" else f"{s_now:.4f} E_s"
        fig.text(*txt_e, f"strain  {100 * e_now:5.2f} %", color="white", fontsize=fs_read, family="monospace")
        if not a.no_values:
            fig.text(*txt_s, f"stress  {fmt}", color="white", fontsize=fs_read, family="monospace")
        if a.cracks:
            fig.text(*txt_b, f"broken  {100 * lost:5.2f} % of bonds", color="white",
                     fontsize=fs_read, family="monospace")
        fig.savefig(os.path.join(fdir, f"f{k:04d}.png"), facecolor=BG)
        plt.close(fig)
        print(f"frame {k:3d}  step {step:7d}  strain {100 * e_now:5.2f} %  stress {s_now:8.4g} {sunit}  "
              f"eta99 {np.percentile(eta[typ == 1], 99):.4f}", flush=True)
        k += 1

    if k == 0:
        sys.exit("no frames in tpms.dump")
    if a.frames_only:
        return
    if not shutil.which("ffmpeg"):
        print(f"ffmpeg not found: {k} frames are in {fdir}/")
        return
    pat = os.path.join(fdir, "f%04d.png")
    hold = f"tpad=stop_mode=clone:stop_duration={a.hold}"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", pat,
                    "-vf", f"{hold},scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", out + ".mp4"], check=True)
    print("wrote", out + ".mp4")
    if a.gif:
        vf = f"{hold},scale=800:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", pat,
                        "-vf", vf, out + ".gif"], check=True)
        print("wrote", out + ".gif")


if __name__ == "__main__":
    main()
