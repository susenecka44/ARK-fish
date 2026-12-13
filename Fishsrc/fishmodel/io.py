"""
I/O for the fish model: reading and cleaning the template, writing meshes,
saving / loading model dictionaries.

Why the template PLY needs its own reader
-----------------------------------------
The template (data/RainbowTrout_rest.ply, or the old BaselineFish.ply) is a Blender
export of a rigged mesh and is richer and messier than the scans:
  * every vertex has float properties  x y z  s t  (UV)  and one skinning weight
    per bone (RainbowTrout: 43 channels head, jaw, spine_001, pectoral_003_L, ...;
    BaselineFish: 104 channels Head1, Spine1, PecFinA1_R, ...), possibly also
    uchar colour properties;
  * faces are mixed polygons (quads + triangles);
  * vertices are duplicated along UV seams (RainbowTrout_rest: 4976 PLY vertices,
    4512 distinct; BaselineFish: 6919 / 6407), and BaselineFish has a few
    coincident vertices / double-sided "flap" triangles at the mouth corners.

`load_baseline` turns this into a clean, closed, manifold triangle mesh:
  1. weld vertices closer than 1e-6 (seam duplicates + coincident vertices),
     averaging their positions and weights;
  2. split quads along their shorter diagonal;
  3. drop degenerate triangles and zero-volume flaps, keep exact duplicates once;
  4. keep the UVs OBJ-style as a separate texture mesh (vt, ft).
The scans are plain triangle meshes and are read with smal_io.read_ply.
"""
import pickle

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ._smal import read_ply, write_ply  # noqa: F401  (re-exported for the scripts)

# PLY scalar type name -> numpy dtype code (all PLY data here is little endian)
_NP_T = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
         "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
         "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def read_rich_ply(path):
    """Read a binary little-endian PLY with arbitrary scalar vertex properties and
    polygons of any length.

    PLY layout: an ASCII header (ending with the line "end_header") that declares
    the elements and their properties, followed by the binary data of each element
    in the declared order:
        element vertex N   -> N fixed-size records (one field per property)
        element face   M   -> M variable-size records: <count> <count indices>

    Parameters
    ----------
    path : str

    Fast path: if every face is a triangle (the large scans, up to 600k faces), the
    face element is read in one go as fixed-size records <count=3> <i0 i1 i2> and
    `polys` is returned as one (M, 3) array; otherwise the faces are walked one by one.

    Returns
    -------
    props : dict  property name -> (N,) float64 array, for every vertex property
            (x, y, z, s, t, and the bone-weight channels of a rigged export)
    polys : list of (k,) int64 arrays, one per face (k = 3 or 4 here), or an (M, 3)
            int64 array when all faces are triangles
    """
    with open(path, "rb") as fh:
        data = fh.read()
    # byte offset just after the "end_header\n" line = start of the binary data
    end = data.index(b"\n", data.index(b"end_header")) + 1
    header = data[:end].decode("ascii").splitlines()
    fmt = [l.split()[1] for l in header if l.startswith("format")][0]
    assert fmt == "binary_little_endian", f"unsupported PLY format {fmt}"
    # elements = [ [name, count, [property tokens, ...]], ... ]
    elements = []
    for line in header:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "element":
            elements.append([tok[1], int(tok[2]), []])
        elif tok[0] == "property":
            # scalar: ["float", "x"];  list: ["list", "uchar", "uint", "vertex_indices"]
            elements[-1][2].append(tok[1:])
    off, props, polys = end, None, []
    for name, count, plist in elements:
        if all(p[0] != "list" for p in plist):
            # fixed-size records: read the whole element at once as a structured array
            dt = np.dtype([(p[1], "<" + _NP_T[p[0]]) for p in plist])
            arr = np.frombuffer(data, dtype=dt, count=count, offset=off)
            off += dt.itemsize * count
            if name == "vertex":
                props = {p[1]: arr[p[1]].astype(np.float64) for p in plist}
        else:
            # variable-size records (mixed quads / triangles): must be walked one by one
            assert len(plist) == 1 and name == "face", "only 'face' with a single list property"
            _, ct, it, _ = plist[0]  # count type, index type
            ct, it = np.dtype("<" + _NP_T[ct]), np.dtype("<" + _NP_T[it])
            # fast path: all triangles -> fixed-size records. If any face is not a
            # triangle, the records after it are misaligned and their counts are not
            # all 3, so the check below falls back to the face-by-face walk.
            rec = np.dtype([("n", ct), ("idx", it, (3,))])
            if len(data) - off >= rec.itemsize * count:
                arr = np.frombuffer(data, dtype=rec, count=count, offset=off)
                if np.all(arr["n"] == 3):
                    polys = arr["idx"].astype(np.int64)
                    off += rec.itemsize * count
                    continue
            for _ in range(count):
                n = int(np.frombuffer(data, dtype=ct, count=1, offset=off)[0])  # polygon size
                off += ct.itemsize
                polys.append(np.frombuffer(data, dtype=it, count=n, offset=off).astype(np.int64))
                off += it.itemsize * n
    return props, polys


def triangulate(polys, P):
    """Convert polygons to triangles.

    * triangles are kept as they are;
    * a quad (a, b, c, d) is split along its SHORTER diagonal:
          |a - c| <= |b - d|   ->  (a, b, c) + (a, c, d)
          otherwise            ->  (a, b, d) + (b, c, d)
      The shorter diagonal gives better-shaped triangles and, for a non-planar
      quad, the less pronounced fold. Vertex order (= orientation) is preserved.
    * larger polygons (not present in BaselineFish) are fan-triangulated.

    Parameters
    ----------
    polys : list of int arrays (vertex indices of each polygon)
    P     : (N, 3) vertex positions (needed for the diagonal lengths)

    Returns
    -------
    (T, 3) int64 triangle array (indices into P)
    """
    if isinstance(polys, np.ndarray) and polys.ndim == 2 and polys.shape[1] == 3:
        return polys.astype(np.int64)  # already triangles (read_rich_ply fast path)
    tris = []
    for p in polys:
        if len(p) == 3:
            tris.append(p)
        elif len(p) == 4:
            a, b, c, d = p
            if np.linalg.norm(P[a] - P[c]) <= np.linalg.norm(P[b] - P[d]):
                tris += [np.array([a, b, c]), np.array([a, c, d])]
            else:
                tris += [np.array([a, b, d]), np.array([b, c, d])]
        else:  # general polygon: fan (does not occur in BaselineFish)
            tris += [np.array([p[0], p[i], p[i + 1]]) for i in range(1, len(p) - 1)]
    return np.array(tris, dtype=np.int64)


def read_mesh(path):
    """Read any scan PLY as a triangle mesh: (V (n, 3) float64, F (m, 3) int64).

    Blender exports (BaselineFish, BullTrout, RainbowTroutSmall, ...) contain quads,
    which smal_io.read_ply rejects ("only triangle meshes supported"); they are read
    with read_rich_ply and split along the shorter diagonal (triangulate). Pure
    triangle meshes take read_rich_ply's vectorised fast path. ASCII / big-endian
    PLYs fall back to smal_io.read_ply (triangles only). Vertices are NOT welded:
    the registration only uses the surface, so UV-seam duplicates do not matter.
    """
    with open(path, "rb") as fh:
        head = fh.read(512)
    if b"binary_little_endian" not in head:
        return read_ply(path)
    props, polys = read_rich_ply(path)
    P = np.stack([props["x"], props["y"], props["z"]], 1)
    return P, triangulate(polys, P)


def load_baseline(path, weld_tol=1e-6):
    """Read the template PLY (RainbowTrout_rest.ply / BaselineFish.ply) and turn it
    into a clean template triangle mesh.

    Steps
    -----
    1. Read positions P (6919 x 3), the 104 weight channels W (6919 x 104) and UVs.
    2. Weld: all pairs of vertices closer than `weld_tol` are edges of a graph;
       each connected component of that graph becomes ONE vertex with
           position = mean of the component's positions
           weights  = mean of the component's weights, renormalised to sum 1.
       The order of first occurrence in the PLY is kept, and
       `ply_to_vertex[i]` = welded index of PLY vertex i.
    3. Triangulate (shorter diagonal) in PLY indices -> `ft` (texture faces, they
       index the UV array), then map through ply_to_vertex -> `f` (geometry faces).
    4. Remove degenerate triangles (two equal corner indices after welding).
    5. Remove duplicates: triangles are grouped by their sorted vertex set.
       Orientation test: rotate each triangle so that its smallest index comes
       first, e.g. (7,5,9) -> (5,9,7). Same orientation -> identical tuples.
         - both orientations in a group  -> zero-volume "flap" -> drop all of them
         - same orientation repeated     -> keep one copy
    Result: RainbowTrout_rest 4512 vertices, 9028 triangles; BaselineFish 6407
    vertices, 12794 triangles; both closed and manifold.

    Parameters
    ----------
    path     : str, path of the template PLY
    weld_tol : float, welding distance (model units, metres)

    Returns
    -------
    dict with
      v             (V, 3)  welded vertex positions
      f             (F, 3)  triangles (indices into v), outward oriented
      weights       (V, B)  per-vertex skinning weights (rows sum to 1)
      bone_names    list of B weight-channel names
      vt            (N, 2)  UV coordinates (one per PLY vertex, seams kept)
      ft            (F, 3)  texture triangles (indices into vt), same order as f
      ply_to_vertex (N,)    PLY vertex index -> welded vertex index
      ply_vertices  (N, 3)  original PLY positions (for the round-trip test)
    """
    props, polys = read_rich_ply(path)
    names = list(props.keys())
    P = np.stack([props["x"], props["y"], props["z"]], 1)
    # every property that is not geometry / UV / normal / colour is a bone weight
    bone_names = [n for n in names if n not in ("x", "y", "z", "s", "t", "nx", "ny", "nz",
                                                "red", "green", "blue", "alpha")]
    W = np.stack([props[b] for b in bone_names], 1) if bone_names else np.zeros((len(P), 0))
    UV = np.stack([props["s"], props["t"]], 1) if "s" in props else None
    # ---- weld: connected components of the "closer than weld_tol" graph
    pairs = cKDTree(P).query_pairs(weld_tol, output_type="ndarray")
    G = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    _, comp = connected_components(G, directed=False)  # comp[i] = component id of PLY vertex i
    _, first, inv = np.unique(comp, return_index=True, return_inverse=True)
    order = np.argsort(first)  # components sorted by the PLY index of their first vertex
    remap = np.empty(len(order), dtype=np.int64)
    remap[order] = np.arange(len(order))
    ply_to_vertex = remap[inv.ravel()]  # PLY index -> welded index (first-occurrence order)
    n = len(order)
    cnt = np.bincount(ply_to_vertex, minlength=n)[:, None]  # PLY vertices per welded vertex
    v = np.zeros((n, 3))
    np.add.at(v, ply_to_vertex, P)  # sum of positions per component ...
    v /= cnt  # ... -> mean position
    w = np.zeros((n, W.shape[1]))
    np.add.at(w, ply_to_vertex, W)
    w = w / w.sum(1, keepdims=True).clip(1e-12)  # mean weights, rows renormalised to 1
    # ---- triangles: texture faces in PLY indices, geometry faces in welded indices
    ft = triangulate(polys, P)
    f = ply_to_vertex[ft]
    good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])  # non-degenerate
    f, ft = f[good], ft[good]
    # ---- duplicates: same vertex set. Opposite orientations -> flap (drop all), same -> keep one
    key = np.sort(f, 1)
    _, grp, gcnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    grp = grp.ravel()
    keep = np.ones(len(f), bool)
    for g in np.where(gcnt > 1)[0]:
        idx = np.where(grp == g)[0]
        # canonical rotation: smallest index first; differs iff orientations differ
        rot = [tuple(np.roll(f[i], -int(np.argmin(f[i])))) for i in idx]
        if len(set(rot)) > 1:  # both orientations present
            keep[idx] = False
        else:
            keep[idx[1:]] = False
    return {"v": v, "f": f[keep], "weights": w, "bone_names": bone_names,
            "vt": UV, "ft": ft[keep], "ply_to_vertex": ply_to_vertex, "ply_vertices": P}


def write_ply_colors(path, v, f, rgb):
    """Write a binary little-endian triangle PLY with per-vertex colours.

    Parameters
    ----------
    path : str
    v    : (V, 3) vertex positions (written as float32)
    f    : (F, 3) triangles
    rgb  : (V, 3) colours in [0, 1] (written as uchar 0..255)
    """
    v = np.asarray(v, dtype="<f4")
    rgb = np.clip(np.asarray(rgb) * 255, 0, 255).astype("u1")
    # one packed record per vertex: x y z (float32) r g b (uint8)
    vdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    va = np.empty(len(v), dtype=vdt)
    va["x"], va["y"], va["z"] = v[:, 0], v[:, 1], v[:, 2]
    va["r"], va["g"], va["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    # one packed record per face: count (=3, uint8) + 3 int32 indices
    fdt = np.dtype([("n", "u1"), ("idx", "<i4", (3,))])
    fa = np.empty(len(f), dtype=fdt)
    fa["n"], fa["idx"] = 3, f
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(va.tobytes())
        fh.write(fa.tobytes())


def write_segmented_ply(path, v, f, face_labels, colors, only=None):
    """Write a mesh coloured by segment with CRISP borders.

    A PLY stores colours per vertex, and a vertex shared by triangles of two segments
    would blend their colours. So the mesh is split: every segment gets its own copy
    of the vertices of its triangles, all coloured with the segment colour
        segment s:  faces  F_s = { t : face_labels[t] = s },
                    vertices = unique corners of F_s (re-indexed), colour colors[s]
    and the pieces are concatenated into one PLY (they touch but are not connected).

    Parameters
    ----------
    path        : output PLY
    v, f        : (V, 3) vertices, (F, 3) triangles
    face_labels : (F,) segment of every triangle
    colors      : (S, 3) colour per segment in [0, 1]
    only        : optional list of segment indices to write (default: all)

    Returns the number of triangles written.
    """
    P, T, C = split_by_label(v, f, face_labels, colors, only)
    if not len(T):
        return 0
    write_ply_colors(path, P, T, C)
    return len(T)


def split_by_label(v, f, face_labels, colors, only=None):
    """Split a mesh into per-label pieces with uniformly coloured vertices (see
    write_segmented_ply). Returns (P (n, 3), T (m, 3), C (n, 3)); drawing (P, T) with
    vertex colours C gives crisp segment borders."""
    segs = range(len(colors)) if only is None else only
    P, T, C, off = [], [], [], 0
    for s in segs:
        fs = f[face_labels == s]
        if not len(fs):
            continue
        used, inv = np.unique(fs, return_inverse=True)
        P.append(v[used])
        T.append(inv.reshape(-1, 3) + off)
        C.append(np.repeat(np.asarray(colors[s], dtype=float)[None], len(used), 0))
        off += len(used)
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
    return np.concatenate(P), np.concatenate(T), np.concatenate(C)


def error_colors(err, vmax):
    """Map errors to a blue -> green -> red colour ramp.

    t = clip(err / vmax, 0, 1)
        red   = clip(2t - 1, 0, 1)      (0 below t = 0.5, 1 at t = 1)
        green = 1 - |2t - 1|            (peak 1 at t = 0.5)
        blue  = clip(1 - 2t, 0, 1)      (1 at t = 0, 0 above t = 0.5)
    So: 0 -> blue, vmax/2 -> green, >= vmax -> red.

    Returns (N, 3) colours in [0, 1].
    """
    t = np.clip(np.asarray(err) / vmax, 0, 1)
    return np.stack([np.clip(2 * t - 1, 0, 1), 1 - np.abs(2 * t - 1), np.clip(1 - 2 * t, 0, 1)], 1)


def save_model(path, md):
    """Pickle a model dictionary (plain numpy arrays / lists / floats, no chumpy)."""
    with open(path, "wb") as fh:
        pickle.dump(md, fh, protocol=4)


def load_model(path):
    """Load a model dictionary written by save_model (fish_template.pkl, fish_model.pkl)."""
    with open(path, "rb") as fh:
        return pickle.load(fh)
