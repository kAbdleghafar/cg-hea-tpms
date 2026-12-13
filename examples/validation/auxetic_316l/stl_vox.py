"""Voxelize a closed binary STL by z-ray parity; report solid fraction and strut thickness (distance transform)."""
import sys, struct, numpy as np
from scipy.ndimage import distance_transform_edt
path, h = sys.argv[1], float(sys.argv[2])            # voxel edge, mm
b = open(path, "rb").read(); nt = struct.unpack("<I", b[80:84])[0]
tri = np.frombuffer(b[84:84 + nt * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"].astype(float)
lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
nx, ny, nz = np.ceil((hi - lo) / h).astype(int)
xs = lo[0] + (np.arange(nx) + 0.5) * h; ys = lo[1] + (np.arange(ny) + 0.5) * h; zs = lo[2] + (np.arange(nz) + 0.5) * h
img = np.zeros((nx, ny, nz), bool)
X, Y = np.meshgrid(xs, ys, indexing="ij"); px, py = X.ravel(), Y.ravel()
hits = [[] for _ in range(px.size)]
v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
for t in range(nt):
    a, bb, c = v0[t], v1[t], v2[t]
    x0, x1 = min(a[0], bb[0], c[0]), max(a[0], bb[0], c[0]); y0, y1 = min(a[1], bb[1], c[1]), max(a[1], bb[1], c[1])
    i0, i1 = np.searchsorted(xs, x0), np.searchsorted(xs, x1); j0, j1 = np.searchsorted(ys, y0), np.searchsorted(ys, y1)
    if i0 >= i1 or j0 >= j1: continue
    I, J = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij"); I, J = I.ravel(), J.ravel()
    qx, qy = xs[I], ys[J]
    d = (bb[1] - c[1]) * (a[0] - c[0]) + (c[0] - bb[0]) * (a[1] - c[1])
    if abs(d) < 1e-14: continue
    l1 = ((bb[1] - c[1]) * (qx - c[0]) + (c[0] - bb[0]) * (qy - c[1])) / d
    l2 = ((c[1] - a[1]) * (qx - c[0]) + (a[0] - c[0]) * (qy - c[1])) / d
    l3 = 1 - l1 - l2
    m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
    z = l1 * a[2] + l2 * bb[2] + l3 * c[2]
    for k, zz in zip((I * ny + J)[m], z[m]): hits[k].append(zz)
for k, hz in enumerate(hits):
    if len(hz) < 2: continue
    hz = np.sort(hz); i, j = divmod(k, ny)
    for z0, z1 in zip(hz[0::2], hz[1::2]):
        img[i, j, (zs > z0) & (zs < z1)] = True
f = img.mean(); dt = distance_transform_edt(img) * h
from skimage.morphology import skeletonize
sk = skeletonize(img)
th = 2 * dt[sk]
print(f"{path.split('/')[-1]}: box {hi - lo} mm, voxels {img.shape}, solid fraction {f:.3f}, solid volume {f * np.prod(hi - lo):.1f} mm3")
print(f"  strut thickness (2 x distance on skeleton): median {np.median(th):.3f} mm, p10 {np.percentile(th, 10):.3f}, p90 {np.percentile(th, 90):.3f}")
np.save(sys.argv[3], img) if len(sys.argv) > 3 else None
