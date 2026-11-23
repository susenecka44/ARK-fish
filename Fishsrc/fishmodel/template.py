"""
Template-side precomputation: body regions, mirror map, mesh graph and the
analytic "part" shape basis (partdirs).

Coordinate frame of BaselineFish.ply (kept for the whole model):
    x = body axis (head at -x, tail at +x), y = left/right (sagittal plane y = 0),
    z = dorsal (+z) / ventral (-z).

Regions come from the Blender skinning weights stored in the PLY; they are used only
as body-part labels (no skinning / no pose in this model).
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

REGIONS = ["head", "trunk", "peduncle", "caudal",
           "pec_fin", "pelv_fin", "dorsal_fin", "anal_fin", "adipose_fin"]
AXIAL = ["head", "trunk", "peduncle", "caudal"]  # ordered from head to tail
FINS = ["pec_fin", "pelv_fin", "dorsal_fin", "anal_fin", "adipose_fin"]
PAIRED_FINS = ["pec_fin", "pelv_fin"]


def region_of_bone(name):
    if name.startswith("PecFin"):
        return "pec_fin"
    if name.startswith("PelvFin"):
        return "pelv_fin"
    if name.startswith("DorsFin"):
        return "dorsal_fin"
    if name.startswith("AnalFin"):
        return "anal_fin"
    if name.startswith("AdipFin"):
        return "adipose_fin"
    if name.startswith(("TailA", "TailB")) or name in ("Tail5", "Tail6", "Tail7"):
        return "caudal"
    if name in ("Tail2", "Tail3", "Tail4"):
        return "peduncle"
    if name in ("Spine1", "Spine2", "Spine3", "Tail1"):
        return "trunk"
    return "head"  # Head*, Jaw*, Mouth*, Gill*, Eye*, Neck*


def region_masks(weights, bone_names):
    """(V, R) soft membership = sum of the skinning weights of the region's bones."""
    M = np.zeros((weights.shape[0], len(REGIONS)))
    for j, b in enumerate(bone_names):
        M[:, REGIONS.index(region_of_bone(b))] += weights[:, j]
    return M / M.sum(1, keepdims=True).clip(1e-12)


# ----------------------------------------------------------------------- mesh graph


def mesh_edges(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def adjacency(edges, n):
    A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return (A + A.T).tocsr()


def smooth(x, A, iters):
    """Uniform Laplacian smoothing x <- (x + mean_neighbours(x)) / 2, `iters` times."""
    deg = np.asarray(A.sum(1)).ravel().clip(1)
    for _ in range(iters):
        x = 0.5 * (x + (A @ x) / (deg[:, None] if x.ndim == 2 else deg))
    return x


def vertex_areas(v, f):
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    out = np.zeros(len(v))
    for i in range(3):
        np.add.at(out, f[:, i], a / 3)
    return out


def mirror_map(v):
    """Index of the mirror image (y -> -y) of every vertex, and the matching error."""
    d, idx = cKDTree(v).query(v * np.array([1.0, -1.0, 1.0]))
    return idx, d


# --------------------------------------------------------------- analytic basis


def _sig(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def axial_boundaries(v, labels, edges):
    """x position of the head|trunk, trunk|peduncle, peduncle|caudal transitions."""
    b = []
    for r0, r1 in zip(AXIAL[:-1], AXIAL[1:]):
        i0, i1 = REGIONS.index(r0), REGIONS.index(r1)
        la, lb = labels[edges[:, 0]], labels[edges[:, 1]]
        cross = ((la == i0) & (lb == i1)) | ((la == i1) & (lb == i0))
        if cross.any():
            b.append(v[edges[cross]].reshape(-1, 3)[:, 0].mean())
        else:
            b.append(0.5 * (v[labels == i0, 0].max() + v[labels == i1, 0].min()))
    return np.array(b)


def midline(v, labels, n_bins=60):
    """Height of the body midline z_mid(x) (centre of the axial cross-section)."""
    axial = np.isin(labels, [REGIONS.index(r) for r in AXIAL])
    x, z = v[axial, 0], v[axial, 2]
    edges = np.linspace(x.min(), x.max(), n_bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)
    cx, cz = [], []
    for i in range(n_bins):
        s = idx == i
        if s.sum() >= 3:
            cx.append(x[s].mean())
            cz.append(0.5 * (z[s].max() + z[s].min()))
    cx, cz = np.array(cx), np.array(cz)
    cz = np.convolve(np.pad(cz, 2, mode="edge"), np.ones(5) / 5, mode="valid")  # light smoothing
    return lambda q: np.interp(q, cx, cz)


def build_partdirs(v, labels, masks, edges, sym):
    """Linear 'part scaling' basis (V, 3, 16) and the column names.

    Each column is the vertex displacement for a unit *relative* change, so alpha = 0.1
    means "10 % longer / higher / wider / bigger":
      len_<r>    smooth stretch of axial segment r along x (everything behind it shifts)
      height_<r> scaling of z about the body midline inside segment r
      width_<r>  scaling of y about the sagittal plane inside segment r
      size_<fin> isotropic scaling of a fin about its base (paired fins: both sides)
    Segments are smooth windows in x (partition of unity), so fins sitting on a segment
    move with it and no cracks appear at segment borders.
    """
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    L = x.max() - x.min()
    tau = 0.03 * L
    b = axial_boundaries(v, labels, edges)
    lo = np.r_[-np.inf, b]
    hi = np.r_[b, np.inf]

    def window(q, r):
        a = 1.0 if np.isinf(lo[r]) else _sig((q - lo[r]) / tau)
        c = 0.0 if np.isinf(hi[r]) else _sig((q - hi[r]) / tau)
        return a - c

    grid = np.linspace(x.min() - 0.05 * L, x.max() + 0.05 * L, 4001)
    zmid = midline(v, labels)
    cols, names = [], []
    for r, name in enumerate(AXIAL):  # length: d_x(x) = integral of the window up to x
        ramp = np.concatenate([[0], np.cumsum(0.5 * (window(grid[1:], r) + window(grid[:-1], r))
                                              * np.diff(grid))])
        d = np.zeros_like(v)
        d[:, 0] = np.interp(x, grid, ramp)
        cols.append(d), names.append(f"len_{name}")
    for r, name in enumerate(AXIAL):  # height about the midline
        d = np.zeros_like(v)
        d[:, 2] = window(x, r) * (z - zmid(x))
        cols.append(d), names.append(f"height_{name}")
    for r, name in enumerate(AXIAL[:3]):  # width (the caudal fin has ~no width)
        d = np.zeros_like(v)
        d[:, 1] = window(x, r) * y
        cols.append(d), names.append(f"width_{name}")
    for fin in FINS:  # fin size: the fin grows away from its base line (base stays put)
        k = REGIONS.index(fin)
        own = labels == k
        base = np.zeros(len(v), bool)
        e_own = own[edges[:, 0]] != own[edges[:, 1]]  # edges leaving the fin
        base[edges[e_own].ravel()] = True
        base &= own
        bpts = v[base]
        # soft closest point on the base line (Gaussian-weighted nearest base vertices)
        kk = min(8, len(bpts))
        dist, nn = cKDTree(bpts).query(v, k=kk)
        h = np.median(dist[base, 1]) if kk > 1 else 1.0
        g = np.exp(-0.5 * ((dist - dist[:, :1]) / max(h, 1e-9)) ** 2)
        foot = (g[..., None] * bpts[nn]).sum(1) / g.sum(1, keepdims=True)
        m = masks[:, k]
        cols.append(m[:, None] * (v - foot)), names.append(f"size_{fin}")
    B = np.stack(cols, 2)
    # exact mirror symmetry (template is symmetric to 1e-7; remove the round-off)
    Bm = B[sym] * np.array([1.0, -1.0, 1.0])[None, :, None]
    return 0.5 * (B + Bm), names


def build_template(base):
    """Everything the model needs from the welded BaselineFish (see io.load_baseline)."""
    v, f = base["v"], base["f"]
    masks = region_masks(base["weights"], base["bone_names"])
    labels = masks.argmax(1)
    edges = mesh_edges(f)
    A = adjacency(edges, len(v))
    sym, sym_err = mirror_map(v)
    soft = smooth(masks, A, 3)
    soft = soft / soft.sum(1, keepdims=True)
    partdirs, part_names = build_partdirs(v, labels, soft, edges, sym)
    fin_mask = np.isin(labels, [REGIONS.index(r) for r in FINS + ["caudal"]])
    return {
        "v_template": v,
        "f": f,
        "shapedirs": np.zeros((len(v), 3, 0)),
        "partdirs": partdirs,
        "part_names": part_names,
        "region_names": REGIONS,
        "region_labels": labels,
        "region_masks": soft,
        "fin_mask": fin_mask,
        "sym_vertex_map": sym,
        "sym_error": float(sym_err.max()),
        "edges": edges,
        "vertex_area": vertex_areas(v, f),
        "vt": base["vt"],
        "ft": base["ft"],
        "ply_to_vertex": base["ply_to_vertex"],
        "template_length": float(v[:, 0].max() - v[:, 0].min()),
    }
