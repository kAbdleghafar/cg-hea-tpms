"""
meso_geometry.py - geometry sources and defect generators for the mesoscale model (meso_tpms.py).

Everything works on the FCC lattice sites of meso_tpms (lengths in units of the TPMS cell edge):
a site is solid or empty, and a defect changes which sites are solid. No mesh is involved.

Geometry from a scan (µCT, or any voxel image)
  load_voxels(path)          .npy, .npz, .tif/.tiff (multi-page stack), .raw (with shape and dtype)
  voxel_solid(img, pos, vs)  solid/empty at the sites from the image (grey values are interpolated
                             and thresholded; Otsu's threshold by default)
  voxelize_tpms(...)         a designed TPMS written as a voxel image (to test the import, or to make
                             a synthetic "scan" with partial-volume blur and noise)

Defects (all reproducible with a seed)
  surface_defects    wall-thickness offset and random surface roughness: a site is solid where
                     d + t + h(x) > 0, with d the signed distance to the surface (lattice estimate),
                     t the offset and h a Gaussian random field (rms height, correlation length)
  add_pores          spherical internal pores up to a target porosity (fraction of the solid)
  add_powder         partially fused powder particles stuck to the surface (added mass fraction)

The smallest feature the model can show is about one site spacing (a / sqrt 2, a = cell edge / res);
the functions warn when a defect is smaller than that.
"""
import os
import warnings

import numpy as np


# ---------------------------------------------------------------- voxel images
def load_voxels(path, raw_shape=None, raw_dtype="uint8", order="zyx"):
    """A 3-D image as an array indexed [x, y, z]. `order` is the axis order of the stored array
    ("zyx": slices along z, the usual order of a TIFF stack or a µCT export)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        img = np.load(path)
    elif ext == ".npz":
        with np.load(path) as z:
            img = z[z.files[0]]
    elif ext in (".tif", ".tiff"):
        img = _read_tiff(path)
    elif ext == ".raw":
        if raw_shape is None:
            raise ValueError(".raw images need --raw-shape (in the stored axis order) and --raw-dtype")
        img = np.fromfile(path, dtype=np.dtype(raw_dtype)).reshape(raw_shape)
    else:
        raise ValueError(f"{path}: use .npy, .npz, .tif/.tiff or .raw")
    if img.ndim != 3:
        raise ValueError(f"{path}: expected a 3-D image, got shape {img.shape}")
    if sorted(order) != ["x", "y", "z"]:
        raise ValueError(f"--voxel-order {order}: use a permutation of xyz")
    return np.transpose(img, [order.index(c) for c in "xyz"])


def _read_tiff(path):
    try:
        import tifffile
        return tifffile.imread(path)
    except ImportError:
        pass
    from PIL import Image, ImageSequence
    with Image.open(path) as im:
        return np.stack([np.array(p) for p in ImageSequence.Iterator(im)])


def otsu(img, bins=256):
    """Otsu's threshold of a grey image (between-class variance maximum)."""
    img = np.asarray(img)
    step = max(1, int(np.ceil((img.size / 2e7) ** (1 / 3))))     # subsample large scans
    v = img[::step, ::step, ::step].astype(np.float32).ravel()
    h, edges = np.histogram(v, bins=bins)
    c = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def voxel_solid(img, pos, voxel_size, threshold=None):
    """Solid mask at positions pos (cell units) from an image indexed [x, y, z] whose voxels are
    voxel_size (cell units) wide, voxel (i, j, k) centred at ((i, j, k) + 0.5) * voxel_size.
    Boolean images are sampled at the nearest voxel; grey images are interpolated (trilinear)
    and compared with the threshold (Otsu's if None). Returns (mask, threshold used)."""
    from scipy.ndimage import map_coordinates
    coords = (pos / voxel_size - 0.5).T
    if img.dtype == bool or (threshold is None and np.unique(img[::4, ::4, ::4]).size <= 2):
        lo, hi = img.min(), img.max()
        t = 0.5 if img.dtype == bool else 0.5 * (float(lo) + float(hi))
        src = img.view(np.uint8) if img.dtype == bool else img        # no float copy of the image
        v = map_coordinates(src, coords, output=np.float32, order=0, mode="nearest")
        return v > t, t
    t = otsu(img) if threshold is None else float(threshold)
    v = map_coordinates(img, coords, output=np.float32, order=1, mode="nearest", prefilter=False)
    return v > t, t


def voxelize_tpms(surface, phase, density, cells, voxel_size, offset=(0, 0, 0), blur=0.0, noise=0.0,
                  seed=0, dtype=np.uint8):
    """A designed TPMS as a voxel image [x, y, z] (0 = empty, max = solid). voxel_size in cell
    units. blur (voxels, Gaussian sigma) mimics the partial-volume edge of a CT image and noise
    adds Gaussian grey noise (fraction of the full range)."""
    import cg_hea_core as core
    from scipy.ndimage import gaussian_filter
    n = np.maximum(1, np.round(np.asarray(cells, float) / voxel_size)).astype(int)
    ax = [(np.arange(k) + 0.5) * voxel_size for k in n]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    f = core.SURFACES[surface](*(2 * np.pi * (X + np.asarray(offset, float))).transpose(3, 0, 1, 2))
    level = core.level_for_density(f.ravel(), phase, density)
    img = core.solid_mask(f, phase, level).astype(np.float32)
    if blur > 0:
        img = gaussian_filter(img, blur, mode="wrap")
    if noise > 0:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    top = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 1.0
    return (np.clip(img, 0, 1) * top).astype(dtype)


# ---------------------------------------------------------------- defects
def _warn_small(name, length, spacing):
    if 0 < length < spacing:
        warnings.warn(f"{name} {length:.3g} is below the site spacing {spacing:.3g} (cell units): "
                      f"under-resolved, raise --res", stacklevel=3)


def signed_distance(pos, solid, a, box=None, reach=None):
    """Signed distance of every site to the solid surface (positive inside), estimated on the
    lattice: distance to the nearest site of the other phase minus half a site spacing. Sites
    farther than `reach` from the surface get +-reach."""
    from scipy.spatial import cKDTree
    s = a / np.sqrt(2)
    reach = np.inf if reach is None else reach + s
    d = np.full(len(pos), np.inf)
    if solid.any() and (~solid).any():
        for src, dst in ((solid, ~solid), (~solid, solid)):
            t = cKDTree(pos[dst], boxsize=box)
            d[src] = t.query(pos[src], distance_upper_bound=reach)[0]
    d = np.minimum(d, reach) - s / 2
    return np.where(solid, d, -d)


def random_field(extent, corr, rng, box_periodic=False, spacing=None):
    """Gaussian random field with unit rms and correlation length corr (Gaussian kernel sigma)
    on a grid covering extent; returns a function of positions."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    h = spacing or corr / 3
    n = np.maximum(4, np.ceil(np.asarray(extent, float) / h).astype(int) + 1)
    g = gaussian_filter(rng.standard_normal(n), corr / h, mode="wrap" if box_periodic else "reflect")
    g /= g.std() or 1.0

    def at(p):
        return map_coordinates(g, (p / h).T, order=1, mode="wrap" if box_periodic else "nearest")
    return at


def surface_defects(pos, solid, a, extent, thickness=0.0, roughness=0.0, corr=0.05, seed=0, box=None):
    """New solid mask with a wall-thickness offset (cell units; > 0 thickens every wall) and a
    random surface roughness (rms height and correlation length, cell units)."""
    s = a / np.sqrt(2)
    if roughness == 0 and thickness == 0:
        return solid.copy()
    _warn_small("roughness height", roughness, s)
    _warn_small("thickness offset", abs(thickness), s)
    if solid.all():
        raise ValueError("surface defects need an empty phase (not a fully solid specimen)")
    reach = abs(thickness) + 4 * roughness + 2 * s
    d = signed_distance(pos, solid, a, box=box, reach=reach)
    h = 0.0
    if roughness > 0:
        h = roughness * random_field(extent, corr, np.random.default_rng(seed), box is not None,
                                     spacing=min(corr / 3, s))(pos)
    return d + thickness + h > 0


def add_pores(pos, solid, a, porosity, radius, radius_sd=0.0, seed=0, box=None):
    """Remove spheres (radius ~ N(radius, radius_sd), cell units) centred in the solid until the
    removed fraction of the solid sites reaches `porosity`. Returns (mask, number of pores)."""
    from scipy.spatial import cKDTree
    if porosity <= 0:
        return solid.copy(), 0
    _warn_small("pore radius", radius, a / np.sqrt(2))
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(solid)
    t = cKDTree(pos[idx], boxsize=box)
    alive = np.ones(len(idx), bool)
    target = porosity * len(idx)
    npores = 0
    while (~alive).sum() < target:
        c = pos[idx[rng.choice(np.flatnonzero(alive))]] + rng.uniform(-0.5, 0.5, 3) * a
        if box is not None:
            c %= box
        r = max(rng.normal(radius, radius_sd) if radius_sd > 0 else radius, 0.5 * a)
        alive[t.query_ball_point(c, r)] = False
        npores += 1
    out = solid.copy()
    out[idx[~alive]] = False
    return out, npores


def add_powder(pos, solid, a, fraction, radius, radius_sd=0.0, seed=0, box=None, embed=0.3):
    """Stick spheres (powder particles, radius ~ N(radius, radius_sd)) to the outside of the
    surface, each sunk into the wall by `embed` x its radius, until the added sites reach
    `fraction` of the solid sites. Returns (mask, number of particles)."""
    from scipy.spatial import cKDTree
    if fraction <= 0:
        return solid.copy(), 0
    _warn_small("powder radius", radius, a / np.sqrt(2))
    rng = np.random.default_rng(seed)
    rmax = radius + 3 * radius_sd
    d = signed_distance(pos, solid, a, box=box, reach=2 * rmax)
    t = cKDTree(pos, boxsize=box)
    out = solid.copy()
    target = solid.sum() + fraction * solid.sum()
    n = 0
    for _ in range(100000):
        if out.sum() >= target:
            break
        r = max(rng.normal(radius, radius_sd) if radius_sd > 0 else radius, a)
        shell = np.flatnonzero((d < -(1 - embed) * r + a / 2) & (d > -(1 - embed) * r - a / 2))
        if not len(shell):
            break
        out[t.query_ball_point(pos[rng.choice(shell)], r)] = True
        n += 1
    return out, n
