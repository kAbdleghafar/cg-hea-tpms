#!/usr/bin/env python3
"""Convert the two Ti-6Al-4V TPMS datasets (Mendeley Data, CC BY 4.0) to clean CSVs and a figure.

    python3 examples/validation/ti64_tpms/prepare.py DATA_A.xlsx DATA_B.xlsx

DATA_A = Data.xlsx  from doi:10.17632/hmvg6rhfxj.2 (gyroid / Schwarz primitive / Split-P, 15-45 %)
DATA_B = Data_.xlsx from doi:10.17632/sp6s9s44mg.2 (gyroid / diamond / primitive, 20 %, 0/30/45 deg builds)
Writes A_*.csv, B_*.csv (strain as a fraction, stress in MPa), geometry_A.csv and ti64_tpms_data.png
next to this script. See README.md for the label corrections.
"""
import csv, os, sys
import numpy as np
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
num = lambda v: isinstance(v, (int, float))


def sheet(path, name):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    return [list(r) for r in wb[name].iter_rows(values_only=True)]


def write(name, e, s):
    with open(os.path.join(HERE, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["strain", "stress_MPa"])
        w.writerows(np.round(np.c_[e, s], 6).tolist())


def dataset_a(path):
    # columns: (crosshead displacement in mm, stress in MPa); 10 mm cubes, so strain = displacement / 10.
    # Labels checked against the peak-force table (peak stress x 100 mm2 = PCF): column 4 is G15 (sheet
    # says G45), columns 12/14 are SP45/SP30 (sheet says SP30/SP45). "SD" in the sheet = Schwarz primitive.
    R = sheet(path, "Compressive stress–strain")
    out = {}
    for j, lab in {0: "G45", 2: "G30", 4: "G15", 6: "P45", 8: "P30", 10: "P15", 12: "SP45", 14: "SP30"}.items():
        a = np.array([[r[j], r[j + 1]] for r in R[3:] if num(r[j]) and num(r[j + 1])])
        out[lab] = (a[:, 0] / 10.0, a[:, 1])
        write(f"A_{lab}.csv", *out[lab])
    G = sheet(path, "Geometric Fidelity  Wall Thickn")
    with open(os.path.join(HERE, "geometry_A.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["surface", "design_density", "design_wall_mm", "printed_wall_mm", "printed_wall_sd_mm",
                    "printed_density", "printed_density_sd"])
        for r, s in zip(G[3:5], ["gyroid", "primitive"]):
            for k, d in enumerate([0.15, 0.30, 0.45]):
                w.writerow([s, d, r[2 + 3 * k], r[3 + 3 * k], r[4 + 3 * k], r[13 + 2 * k], r[14 + 2 * k]])
    return out


def dataset_b(path):
    # columns: (stress MPa, strain %); rows after failure are padded with stress 1.0 and are dropped.
    for name, tag in [("AS-Printed Compression test", "AP"), ("HT Compression Test Data", "HT")]:
        R = sheet(path, name)
        for j in range(0, len(R[0]), 2):
            if R[0][j] is None:
                continue
            a = np.array([[r[j + 1], r[j]] for r in R[2:] if num(r[j]) and num(r[j + 1])])
            a = a[: np.where(a[:, 1] > 1.0)[0][-1] + 1]
            lab = R[0][j].replace("_SD_", "_D_").replace("_SP_", "_P_")
            write(f"B_{lab}.csv", a[:, 0] / 100, a[:, 1])


def figure(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"15": "#9cc3f0", "30": "#4a8fdc", "45": "#0f4a96"}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, top, title in zip(axs, ["G", "P", "SP"], ["Sheet gyroid", "Schwarz primitive (sheet)", "Split-P"]):
        for d in ["15", "30", "45"]:
            if top + d in curves:
                e, s = curves[top + d]
                ax.plot(e * 100, s, color=cols[d], lw=1.8, label=f"design ρ 0.{d}")
        ax.set(title=title, xlabel="crosshead strain (%)", ylabel="stress (MPa)", xlim=(0, 30))
        ax.legend(frameon=False); ax.grid(color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "LPBF Ti-6Al-4V, 10 mm cubes (doi:10.17632/hmvg6rhfxj.2, CC BY 4.0). Strain from the "
             "crosshead: the elastic slope includes machine compliance.", fontsize=9, color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(HERE, "ti64_tpms_data.png"), dpi=130)


if __name__ == "__main__":
    a, b = sys.argv[1:3]
    curves = dataset_a(a)
    dataset_b(b)
    figure(curves)
    print("wrote CSVs, geometry_A.csv and ti64_tpms_data.png to", HERE)
