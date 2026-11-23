"""
I/O for the fish model.

BaselineFish.ply (exported from Blender) is richer than the scans:
  * per-vertex float properties x y z, s t (UV) and one skinning-weight channel
    per bone (104 channels: Head1, Spine1, PecFinA1_R, ...),
  * mixed polygons (quads + triangles),
  * vertices duplicated along UV seams (6919 PLY vertices, 6409 distinct ones).

`load_baseline` turns this into a clean triangle mesh: seam duplicates are welded
(same position AND same weights), quads are split along their shorter diagonal, and
the UVs are kept OBJ-style as a separate (vt, ft) texture mesh.
The scans are plain triangle meshes and are read with smal_io.read_ply.
"""
import pickle

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ._smal import read_ply, write_ply  # noqa: F401  (re-exported)

_NP_T = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
         "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
         "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def read_rich_ply(path):
    """Binary little-endian PLY with arbitrary scalar vertex properties and polygons.

    Returns (props, polys): props is a dict name -> (N,) array for every vertex
    property, polys a list of int arrays (one per face, any length).
    """
    with open(path, "rb") as fh:
        data = fh.read()
    end = data.index(b"\n", data.index(b"end_header")) + 1
    header = data[:end].decode("ascii").splitlines()
    fmt = [l.split()[1] for l in header if l.startswith("format")][0]
    assert fmt == "binary_little_endian", f"unsupported PLY format {fmt}"
    elements = []
    for line in header:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "element":
            elements.append([tok[1], int(tok[2]), []])
        elif tok[0] == "property":
            elements[-1][2].append(tok[1:])
    off, props, polys = end, None, []
    for name, count, plist in elements:
        if all(p[0] != "list" for p in plist):
            dt = np.dtype([(p[1], "<" + _NP_T[p[0]]) for p in plist])
            arr = np.frombuffer(data, dtype=dt, count=count, offset=off)
            off += dt.itemsize * count
            if name == "vertex":
                props = {p[1]: arr[p[1]].astype(np.float64) for p in plist}
        else:
            assert len(plist) == 1 and name == "face", "only 'face' with a single list property"
            _, ct, it, _ = plist[0]
            ct, it = np.dtype("<" + _NP_T[ct]), np.dtype("<" + _NP_T[it])
            for _ in range(count):
                n = int(np.frombuffer(data, dtype=ct, count=1, offset=off)[0])
                off += ct.itemsize
                polys.append(np.frombuffer(data, dtype=it, count=n, offset=off).astype(np.int64))
                off += it.itemsize * n
    return props, polys


def triangulate(polys, P):
    """Fan-free triangulation: triangles kept, quads split along the shorter diagonal."""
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


def load_baseline(path, weld_tol=1e-6):
    """BaselineFish.ply -> dict(v, f, weights, bone_names, vt, ft, ply_to_vertex).

    Vertices closer than `weld_tol` are merged (UV-seam duplicates, plus a few
    coincident vertices at the mouth corners), their weights averaged. Degenerate
    triangles and zero-volume 'flaps' (the same triangle twice with opposite
    orientation) are removed, exact duplicate triangles kept once.
    """
    props, polys = read_rich_ply(path)
    names = list(props.keys())
    P = np.stack([props["x"], props["y"], props["z"]], 1)
    bone_names = [n for n in names if n not in ("x", "y", "z", "s", "t", "nx", "ny", "nz",
                                                "red", "green", "blue", "alpha")]
    W = np.stack([props[b] for b in bone_names], 1) if bone_names else np.zeros((len(P), 0))
    UV = np.stack([props["s"], props["t"]], 1) if "s" in props else None
    # weld: connected components of the "closer than weld_tol" graph
    pairs = cKDTree(P).query_pairs(weld_tol, output_type="ndarray")
    G = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    _, comp = connected_components(G, directed=False)
    _, first, inv = np.unique(comp, return_index=True, return_inverse=True)
    order = np.argsort(first)  # keep the original PLY order of first occurrences
    remap = np.empty(len(order), dtype=np.int64)
    remap[order] = np.arange(len(order))
    ply_to_vertex = remap[inv.ravel()]
    n = len(order)
    cnt = np.bincount(ply_to_vertex, minlength=n)[:, None]
    v = np.zeros((n, 3))
    np.add.at(v, ply_to_vertex, P)
    v /= cnt
    w = np.zeros((n, W.shape[1]))
    np.add.at(w, ply_to_vertex, W)
    w = w / w.sum(1, keepdims=True).clip(1e-12)
    ft = triangulate(polys, P)  # triangles in PLY indices (= texture faces)
    f = ply_to_vertex[ft]
    good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f, ft = f[good], ft[good]
    # duplicates: same vertex set. Opposite orientations -> flap (drop all), same -> keep one
    key = np.sort(f, 1)
    _, grp, gcnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    grp = grp.ravel()
    keep = np.ones(len(f), bool)
    for g in np.where(gcnt > 1)[0]:
        idx = np.where(grp == g)[0]
        rot = [tuple(np.roll(f[i], -int(np.argmin(f[i])))) for i in idx]
        if len(set(rot)) > 1:  # both orientations present
            keep[idx] = False
        else:
            keep[idx[1:]] = False
    return {"v": v, "f": f[keep], "weights": w, "bone_names": bone_names,
            "vt": UV, "ft": ft[keep], "ply_to_vertex": ply_to_vertex, "ply_vertices": P}


def write_ply_colors(path, v, f, rgb):
    """Binary PLY with per-vertex uchar colours (for error maps)."""
    v = np.asarray(v, dtype="<f4")
    rgb = np.clip(np.asarray(rgb) * 255, 0, 255).astype("u1")
    vdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    va = np.empty(len(v), dtype=vdt)
    va["x"], va["y"], va["z"] = v[:, 0], v[:, 1], v[:, 2]
    va["r"], va["g"], va["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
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


def error_colors(err, vmax):
    """Blue (0) -> green -> red (>= vmax)."""
    t = np.clip(np.asarray(err) / vmax, 0, 1)
    return np.stack([np.clip(2 * t - 1, 0, 1), 1 - np.abs(2 * t - 1), np.clip(1 - 2 * t, 0, 1)], 1)


def save_model(path, md):
    with open(path, "wb") as fh:
        pickle.dump(md, fh, protocol=4)


def load_model(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)
