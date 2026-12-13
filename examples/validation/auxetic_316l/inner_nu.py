"""Inner-region Poisson's ratio of a block run, from its tpms.dump (z = loading axis).

    python3 inner_nu.py RUN/tpms.dump > nu.txt

Two measures, each frame against frame 0:
- bulk: particles in the central half of the box in every direction; the strains are the slopes
  of linear fits u_i(x_i), and nu_x = -e_xx / e_zz, nu_y = -e_yy / e_zz.
- face: particles within 1 mm of each side face, in the central half of that face (like the
  test's DIC window); lateral strain from the mean displacement of the two opposite faces,
  axial strain from the fit u_z(z) on the same particles.
Columns: step, e_zz of the inner box, nu_x and nu_y (bulk), nu_x and nu_y (face).
"""
import sys, numpy as np
fn = sys.argv[1]
frames = []
with open(fn) as f:
    while True:
        l = f.readline()
        if not l: break
        step = int(f.readline()); f.readline(); n = int(f.readline()); f.readline()
        for _ in range(3): f.readline()
        f.readline()
        a = np.loadtxt(f, max_rows=n)
        a = a[np.argsort(a[:, 0])]
        frames.append((step, a[:, 2:5].copy()))
x0 = frames[0][1]; lo = x0.min(0); hi = x0.max(0); L = hi - lo; c = (lo + hi) / 2
inner = np.all(np.abs(x0 - c) < L / 4, axis=1)
def slope(u, x):
    A = np.vstack([x, np.ones_like(x)]).T
    return np.linalg.lstsq(A, u, rcond=None)[0][0]
print("# step  ezz_inner  nu_x_bulk  nu_y_bulk   face_nu_x  face_nu_y   (z = loading)")
for step, x in frames[1:]:
    u = x - x0; m = inner
    e = [slope(u[m, i], x0[m, i]) for i in range(3)]
    res = [step, e[2], -e[0] / e[2], -e[1] / e[2]]
    for i in (0, 1):
        j = 1 - i  # in-plane lateral direction on face normal to i
        win = (np.abs(x0[:, j] - c[j]) < L[j] / 4) & (np.abs(x0[:, 2] - c[2]) < L[2] / 4)
        a = win & (x0[:, i] < lo[i] + 1.0); b = win & (x0[:, i] > hi[i] - 1.0)
        width = x0[b, i].mean() - x0[a, i].mean()
        el = (u[b, i].mean() - u[a, i].mean()) / width
        # face axial strain from the same face windows
        ez = np.mean([slope(u[s, 2], x0[s, 2]) for s in (a, b)])
        res.append(-el / ez)
    print("{:7d} {:9.5f} {:9.4f} {:9.4f} {:8.4f} {:8.4f}".format(*res))
