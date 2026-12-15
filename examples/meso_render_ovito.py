#!/usr/bin/env python3
"""Render a meso_tpms.py compression run with OVITO: ray-traced particles coloured by OVITO's
atomic shear strain, with a live stress-strain inset.

The 3D scene is rendered by OVITO itself (Python module `ovito`), with its Tachyon ray tracer:
shaded spheres, ambient occlusion and shadows, a colour legend, a coordinate tripod and text
labels. The stress-strain curve is a small matplotlib inset pasted onto each frame.

Pipeline (the same steps as in the OVITO desktop program):
  1. LAMMPS dump  tpms.dump  (id type x y z [c_nb])
  2. Atomic strain (reference: frame 0, cutoff 1.05 a), giving "Shear Strain"
  3. Colour coding of Shear Strain on the lattice particles (type 1), Rainbow, 0..--vmax
  4. Grip particles (type 2, 3) grey
  5. --cracks: particles that lost >= 1/3 of their initial bonds (c_nb vs frame 0) magenta
  6. Particles with no bonds left (single loose particles) removed; --keep-free keeps them
  7. --replicate NX NY NZ (periodic runs): copies of the cell side by side, after the strain is computed

    pip install ovito                       # OVITO Python module (free)
    apt install mesa-vulkan-drivers         # software Vulkan driver, if the machine has no GPU
    python3 examples/meso_render_ovito.py RUN_DIR --cracks --stress-scale 121351 --out G30
    python3 examples/meso_render_ovito.py RUN_DIR --preview 40        # one frame, OUT_preview.png
    python3 examples/meso_render_ovito.py RUN_DIR ... --reference test.csv --reference-label "test"

--reference draws a measured curve (CSV: strain as a fraction, stress_MPa) in the inset next to
the simulation, e.g. the compliance-corrected Ti-6Al-4V tests that
examples/validation/ti64_tpms/checks.py writes to WORKDIR/test_corrected/.

The camera is fixed from the first frame, so the view does not jump when fragments fly off.
Frames go to OUT_ovito_frames/ and are encoded with ffmpeg (mp4, optional gif).
Rendering takes about 15-20 s per 1280 x 720 frame for 46,000 particles on one CPU core.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meso_animate import default_titles  # noqa: E402

GREY = (0.62, 0.64, 0.66)
CRACK = (1.0, 0.0, 0.85)


def build_pipeline(run, a, vmax, cracks, keep_free, cmap, replicate=None):
    from ovito.io import import_file
    from ovito.modifiers import (AssignColorModifier, AtomicStrainModifier, ColorCodingModifier,
                                 ComputePropertyModifier, DeleteSelectedModifier,
                                 ExpressionSelectionModifier, FreezePropertyModifier)
    pipe = import_file(os.path.join(run, "tpms.dump"))
    has_nb = "c_nb" in pipe.source.data.particles.keys()
    if cracks and not has_nb:
        sys.exit("--cracks needs the c_nb column in tpms.dump")
    m = pipe.modifiers
    m.append(AtomicStrainModifier(cutoff=1.05 * a, reference_frame=0))
    m.append(ExpressionSelectionModifier(expression="ParticleType == 1"))
    grad = {"rainbow": ColorCodingModifier.Rainbow, "viridis": ColorCodingModifier.Viridis,
            "hot": ColorCodingModifier.Hot, "jet": ColorCodingModifier.Jet}[cmap]()
    cc = ColorCodingModifier(property="Shear Strain", start_value=0.0, end_value=vmax,
                             gradient=grad, only_selected=True)
    m.append(cc)
    m.append(ExpressionSelectionModifier(expression="ParticleType != 1"))
    m.append(AssignColorModifier(color=GREY))
    if has_nb:
        m.append(FreezePropertyModifier(source_property="c_nb", destination_property="nb0", freeze_at=0))
        m.append(ComputePropertyModifier(output_property="LostBonds",
                                         expressions=["nb0 > 0 ? 1 - c_nb / nb0 : 0"]))
        if cracks:
            m.append(ExpressionSelectionModifier(expression="ParticleType == 1 && LostBonds >= 0.3333"))
            m.append(AssignColorModifier(color=CRACK))
        if not keep_free:
            m.append(ExpressionSelectionModifier(expression="c_nb == 0"))
            m.append(DeleteSelectedModifier())
    if replicate and any(n > 1 for n in replicate):
        from ovito.modifiers import ReplicateModifier
        m.append(ReplicateModifier(num_x=replicate[0], num_y=replicate[1], num_z=replicate[2], adjust_box=True))
    return pipe, cc, has_nb


def camera(vp, size, zoom, shift, pos0):
    """Fit the scene into the view the way OVITO's "Zoom all" does, then move the camera in by
    `zoom` and sideways so the object sits left of centre by `shift` of the image width (room for
    the inset on the right). Called once, on the first frame: the camera stays fixed."""
    vp.zoom_all(size)
    pos, d = np.array(vp.camera_pos), np.array(vp.camera_dir) / np.linalg.norm(vp.camera_dir)
    target = (pos0.min(0) + pos0.max(0)) / 2
    dist = np.dot(target - pos, d) / zoom
    right = np.cross(d, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    aspect = size[0] / size[1]
    half_w = dist * math.tan(vp.fov) * (aspect if aspect > 1 else 1)
    vp.camera_pos = tuple(target - d * dist + right * shift * 2 * half_w)


def inset(path, eps, sig, e_now, s_now, emax, sunit, no_values, w, h, dark, ref=None, ref_label="test"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fg, dim = ("#e8e8e8", "#8c8c8c") if dark else ("#222222", "#9a9a9a")
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0.2, 0.2, 0.76, 0.74])
    ax.patch.set_alpha(0)
    top = sig.max()
    if ref is not None:                                   # measured curve, drawn in full from the start
        er, sr = ref
        mr = er <= emax
        ax.plot(100 * er[mr], sr[mr], color="#1f77b4", lw=3.2, alpha=0.45, solid_capstyle="round")
        top = max(top, sr[mr].max())
    ax.plot(100 * eps, sig, color=dim, lw=1.2)
    m = eps <= e_now + 1e-12
    ax.plot(100 * eps[m], sig[m], color="#d62728", lw=2.2)
    ax.plot([100 * e_now], [s_now], "o", color="#d62728", ms=6)
    if ref is not None:
        from matplotlib.lines import Line2D
        ax.legend([Line2D([], [], color="#d62728", lw=2.2), Line2D([], [], color="#1f77b4", lw=3.2, alpha=0.45)],
                  ["simulation", ref_label], loc="upper right", fontsize=9, frameon=False, labelcolor=fg)
    ax.set_xlim(0, 100 * emax)
    ax.set_ylim(min(0, sig.min()), top * (1.25 if ref is not None else 1.12))
    ax.set_xlabel("strain (%)", color=fg, fontsize=11)
    ax.set_ylabel("stress" if no_values else f"stress ({sunit})", color=fg, fontsize=11)
    ax.tick_params(colors=fg, labelsize=9)
    if no_values:
        ax.set_yticklabels([])
    for k, sp in ax.spines.items():
        sp.set_color(fg)
        sp.set_visible(k in ("left", "bottom"))
    fig.savefig(path, transparent=True)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", help="run folder with meso.json, tpms.dump and stress_strain.txt")
    p.add_argument("--out", help="output prefix (default RUN/ovito): OUT.mp4, OUT.gif, OUT_ovito_frames/")
    p.add_argument("--title", help="title line (default from meso.json)")
    p.add_argument("--subtitle", help="second line (default from meso.json)")
    p.add_argument("--vmax", type=float, default=0.08, help="top of the shear-strain colour scale (0.08)")
    p.add_argument("--cmap", choices=["rainbow", "viridis", "hot", "jet"], default="rainbow",
                   help="OVITO colour gradient (rainbow)")
    p.add_argument("--az", type=float, default=38, help="camera azimuth, degrees (38)")
    p.add_argument("--el", type=float, default=22, help="camera elevation, degrees (22)")
    p.add_argument("--fov", type=float, default=35, help="perspective field of view, degrees (35)")
    p.add_argument("--zoom", type=float, default=0.95, help="zoom relative to OVITO's zoom-all view (0.95)")
    p.add_argument("--radius", type=float, default=1.0,
                   help="particle radius as a share of half the contact distance (FCC: a/sqrt(2); random "
                        "packings: their contact diameter from meso.json) (1.0)")
    p.add_argument("--replicate", nargs=3, type=int, metavar=("NX", "NY", "NZ"),
                   help="periodic runs: show NX x NY x NZ copies of the cell (e.g. 2 2 2)")
    p.add_argument("--size", nargs=2, type=int, default=[1280, 720], help="frame size in pixels (1280 720)")
    p.add_argument("--background", choices=["white", "dark"], default="white",
                   help="render background: white (OVITO's default for images) or dark grey")
    p.add_argument("--no-ao", action="store_true", help="no ambient occlusion (faster)")
    p.add_argument("--aa", type=int, default=12, help="antialiasing samples per pixel (12)")
    p.add_argument("--cracks", action="store_true", help="colour particles that lost >= 1/3 of their bonds")
    p.add_argument("--keep-free", action="store_true", help="keep particles with no bonds left")
    p.add_argument("--no-inset", action="store_true", help="no stress-strain inset")
    p.add_argument("--reference", metavar="CSV",
                   help="measured curve to draw in the inset: CSV with columns strain (fraction), stress_MPa")
    p.add_argument("--reference-label", default="test", help="legend label of --reference (test)")
    p.add_argument("--no-values", action="store_true", help="hide stress values")
    p.add_argument("--stress-scale", type=float,
                   help="MPa per unit E_s, for runs without units in meso.json")
    p.add_argument("--every", type=int, default=1, help="use every n-th dump frame (1)")
    p.add_argument("--preview", type=int, metavar="FRAME", help="render only this dump frame to OUT_preview.png")
    p.add_argument("--fps", type=int, default=12, help="video frame rate (12)")
    p.add_argument("--hold", type=float, default=2.0, help="seconds to hold the last frame (2)")
    p.add_argument("--gif", action="store_true", help="also write OUT.gif (800 px wide)")
    p.add_argument("--frames-only", action="store_true", help="write the PNG frames, no video")
    a = p.parse_args(argv)

    from ovito.qt_compat import QtCore
    from ovito.vis import (ColorLegendOverlay, CoordinateTripodOverlay, TachyonRenderer,
                           TextLabelOverlay, Viewport)
    from PIL import Image

    meta = json.load(open(os.path.join(a.run, "meso.json")))
    spacing = meta["a"]
    out = a.out or os.path.join(a.run, "ovito")
    W, H = a.size
    dark = a.background == "dark"
    bg = (0.11, 0.11, 0.12) if dark else (1.0, 1.0, 1.0)
    fg = (0.92, 0.92, 0.92) if dark else (0.1, 0.1, 0.1)
    dim = (0.65, 0.65, 0.65) if dark else (0.38, 0.38, 0.38)

    units = meta.get("units")
    scale, sunit = (units["E_s_GPa"] * 1000, "MPa") if units else (1.0, "E_s")
    if a.stress_scale:
        scale, sunit = a.stress_scale, "MPa"
    ss = np.loadtxt(os.path.join(a.run, "stress_strain.txt"), comments="#", ndmin=2)
    if len(ss) > 1 and ss[0, 0] == 0:                     # step-0 row: settling transient before loading
        ss = ss[1:]
    steps_ss, eps_ss, sig_ss = ss[:, 0], ss[:, 1], ss[:, 2] * scale
    emax = meta.get("strain", eps_ss.max())
    ref = None
    if a.reference:
        r = np.loadtxt(a.reference, delimiter=",", skiprows=1, ndmin=2)
        ref = (r[:, 0], r[:, 1])
    title, subtitle = default_titles(meta)
    title = (a.title or title).replace(": mesoscale compression", "")
    subtitle = a.subtitle or subtitle

    if a.replicate and not meta.get("periodic"):
        sys.exit("--replicate needs a periodic run")
    pipe, cc, has_nb = build_pipeline(a.run, spacing, a.vmax, a.cracks, a.keep_free, a.cmap, a.replicate)
    d0 = pipe.compute(0)
    lat0 = np.asarray(d0.particles.positions)
    nb_total0 = float(np.sum(pipe.source.compute(0).particles["c_nb"])) if has_nb else None
    pipe.add_to_scene()
    src = pipe.source.data
    src.particles_.vis.radius = a.radius * 0.5 * (meta.get("contact") or spacing / math.sqrt(2))
    if meta.get("periodic"):
        src.cell_.vis.rendering_color = dim
        src.cell_.vis.line_width = 0.08 * spacing
    else:
        src.cell_.vis.enabled = False                  # shrink-wrapped box: follows loose fragments

    shift = 0.0 if a.no_inset else 0.06
    az, el = math.radians(a.az), math.radians(a.el)
    vp = Viewport(type=Viewport.Type.Perspective, fov=math.radians(a.fov),
                  camera_dir=(-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)))
    camera(vp, (W, H), a.zoom, shift, lat0)

    AL = QtCore.Qt.AlignmentFlag
    font = dict(font_family="DejaVu Sans")
    def label(text, align, x, y, size, color, **kw):
        o = TextLabelOverlay(text=text, alignment=align, offset_x=x, offset_y=y, font_size=size,
                             text_color=color, **font, **kw)
        vp.overlays.append(o)
        return o

    label(title, AL.AlignLeft | AL.AlignTop, 0.015, -0.02, 0.042, fg)
    label(subtitle, AL.AlignLeft | AL.AlignTop, 0.015, -0.09, 0.024, dim)
    readout = [label("", AL.AlignRight | AL.AlignTop, -0.02, -0.15 - 0.05 * n, 0.034, fg) for n in range(3)]
    vp.overlays.append(ColorLegendOverlay(modifier=cc, title="Shear strain", orientation=QtCore.Qt.Orientation.Horizontal,
                                          alignment=AL.AlignRight | AL.AlignTop, offset_x=-0.025, offset_y=-0.34,
                                          legend_size=0.32, aspect_ratio=7, font_size=0.12, text_color=fg,
                                          format_string="%.2f", **font))
    if a.cracks:
        label("■  lost ≥ 1/3 of bonds", AL.AlignRight | AL.AlignTop, -0.025, -0.47, 0.03, CRACK)
    vp.overlays.append(CoordinateTripodOverlay(size=0.075, alignment=AL.AlignLeft | AL.AlignBottom,
                                               offset_x=0.01, offset_y=0.01, axis1_color=(0.85, 0.1, 0.1),
                                               axis2_color=(0.1, 0.6, 0.1), axis3_color=(0.15, 0.3, 0.9), **font))
    renderer = TachyonRenderer(ambient_occlusion=not a.no_ao, antialiasing_samples=a.aa, shadows=True,
                               direct_light_intensity=0.9)

    nframes = pipe.source.num_frames
    frames = [a.preview] if a.preview is not None else list(range(0, nframes, a.every))
    fdir = out + "_ovito_frames"
    os.makedirs(fdir, exist_ok=True)
    for f in os.listdir(fdir):
        if f.startswith("f") and f.endswith(".png"):
            os.remove(os.path.join(fdir, f))
    tmp = os.path.join(fdir, "_scene.png")
    tmp_inset = os.path.join(fdir, "_inset.png")
    iw, ih = int(0.34 * W), int(0.42 * H)
    for k, fr in enumerate(frames):
        data = pipe.compute(fr)
        step = int(data.attributes["Timestep"])
        e_now = float(np.interp(step, steps_ss, eps_ss))
        s_now = float(np.interp(step, steps_ss, sig_ss))
        lines = [f"strain {100 * e_now:5.2f} %"]
        if not a.no_values:
            lines.append(f"stress {s_now:.0f} MPa" if sunit == "MPa" else f"stress {s_now:.4f} E_s")
        if has_nb and a.cracks:
            lines.append(f"broken bonds {100 * (1 - np.sum(pipe.source.compute(fr).particles['c_nb']) / nb_total0):4.2f} %")
        for o, t in zip(readout, lines + [""] * 3):
            o.text = t
        vp.render_image(size=(W, H), frame=fr, filename=tmp, background=bg, renderer=renderer)
        img = Image.open(tmp).convert("RGBA")
        if not a.no_inset:
            inset(tmp_inset, eps_ss, sig_ss, e_now, s_now, emax, sunit, a.no_values, iw, ih, dark,
                  ref, a.reference_label)
            img.alpha_composite(Image.open(tmp_inset), (W - iw - int(0.015 * W), H - ih - int(0.03 * H)))
        name = out + "_preview.png" if a.preview is not None else os.path.join(fdir, f"f{k:04d}.png")
        img.convert("RGB").save(name)
        print(f"frame {k:3d}/{len(frames)}  dump frame {fr}  strain {100 * e_now:5.2f} %  "
              f"stress {s_now:8.4g} {sunit}", flush=True)
    for t in (tmp, tmp_inset):
        if os.path.exists(t):
            os.remove(t)
    if a.preview is not None:
        print("wrote", out + "_preview.png")
        return
    if a.frames_only:
        return
    if not shutil.which("ffmpeg"):
        print(f"ffmpeg not found: frames are in {fdir}/")
        return
    pat = os.path.join(fdir, "f%04d.png")
    hold = f"tpad=stop_mode=clone:stop_duration={a.hold}"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", pat,
                    "-vf", f"{hold},scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", out + ".mp4"], check=True)
    print("wrote", out + ".mp4")
    if a.gif:
        vf = f"{hold},scale=800:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=192[p];[s1][p]paletteuse=dither=bayer"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", pat,
                        "-vf", vf, out + ".gif"], check=True)
        print("wrote", out + ".gif")


if __name__ == "__main__":
    main()
