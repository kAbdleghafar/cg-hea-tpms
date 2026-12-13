"""Prepare the 3DINVH XCT scan (Zenodo 21704689) for `meso_tpms.py build --voxels`.

    python3 prep_scan.py 3DINVH_11d5um_8bit_1363x1476x1392.raw scan_23um.npy

Steps:
1. Read the 8-bit raw volume (z, y, x = 1392, 1476, 1363 voxels of 11.5 µm) as a memory map.
2. Average 2 x 2 x 2 blocks, giving 23 µm voxels. This takes about 1/8 of the memory; the full
   image does not fit in 15 GB once labelled.
3. Threshold (default 124, Otsu gives 124-128), keep the largest connected piece, and crop to its
   bounding box. Loose specks outside it are set to 0.
4. Cut the end plates flat: drop rows at both ends of the loading axis (scan y), so the grips in
   the model are the same size top and bottom.

The loading axis is scan y. Build with `--voxel-size 23 --voxel-order yzx` so it becomes model z.
"""
import argparse
import numpy as np
from scipy import ndimage as ndi

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("raw"); p.add_argument("out")
p.add_argument("--shape", type=int, nargs=3, default=(1392, 1476, 1363), metavar=("Z", "Y", "X"))
p.add_argument("--threshold", type=int, default=124)
p.add_argument("--trim-y", type=int, nargs=2, default=(14, 15), metavar=("LOW", "HIGH"),
               help="rows (23 µm) removed at each end of the loading axis")
a = p.parse_args()

Z, Y, X = a.shape
v = np.memmap(a.raw, dtype=np.uint8, mode="r", shape=(Z, Y, X))
out = np.empty((Z // 2, Y // 2, X // 2), np.uint8)
for k in range(0, Z // 2, 32):                                   # chunked 2x block mean
    b = np.asarray(v[2 * k:2 * min(k + 32, Z // 2), :Y // 2 * 2, :X // 2 * 2], dtype=np.uint16)
    out[k:k + b.shape[0] // 2] = b.reshape(b.shape[0] // 2, 2, Y // 2, 2, X // 2, 2).mean(axis=(1, 3, 5)).astype(np.uint8)
del v

t = a.threshold
lab, n = ndi.label(out > t)
sz = np.bincount(lab.ravel()); sz[0] = 0; big = sz.argmax()
keep = lab == big; del lab
print(f"{n} pieces; the largest holds {sz[big] / sz.sum():.4f} of the solid voxels")
sl = ndi.find_objects(keep.astype(np.uint8))[0]
crop = out[sl].copy(); k2 = keep[sl]
crop[(crop > t) & ~k2] = 0
lo, hi = a.trim_y
crop = crop[:, lo:crop.shape[1] - hi, :]
np.save(a.out, crop)
m = crop > t
print(f"saved {a.out}: {crop.shape} voxels (z, y, x) of 23 µm = "
      f"{' x '.join(f'{s * 0.023:.2f}' for s in crop.shape)} mm, solid fraction {m.mean():.3f}")
print("solid fraction of the end rows (scan y):", m.mean(axis=(0, 2))[:3].round(2), m.mean(axis=(0, 2))[-3:].round(2))
