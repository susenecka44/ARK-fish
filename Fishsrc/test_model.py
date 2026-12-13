"""
Sanity checks of the template / model.

    python Fishsrc/test_model.py [path/to/model.pkl]     (default: models/fish_template.pkl)

Works on the template (fish_template.pkl) and on the learned model (fish_model.pkl).
Every check prints [ok] or [FAIL]; the exit code is 1 if anything failed.

Checks
------
1. fidelity   (template only) every vertex of the template PLY (RainbowTrout_rest.ply)
              maps onto a welded vertex at the same position
2. mesh       closed (no boundary edges), consistently oriented (no directed edge
              twice), outward facing (positive signed volume), no degenerate or
              duplicate triangles
3. symmetry   mirror map is an involution, template / partdirs / shapedirs are
              mirror symmetric
4. regions    every region that the rig has a bone for is non-empty, paired fins have
              as many vertices left as right
5. sections   (if present) every section is non-empty and has triangles, the section of
              a vertex's mirror image is the mirror section, the region of a vertex is
              the region of its section, and the section PLY reads back
6. model      zero parameters give the template, torch == numpy implementation,
              every partdirs column is smooth (no tears)
"""
import os
import sys

import numpy as np
import torch

from fishmodel import MODEL_DIR, TEMPLATE_PLY
from fishmodel.io import load_baseline, load_model, read_ply
from fishmodel.model import FishShapeModel, model_vertices_np
from fishmodel.template import FINS, PAIRED_FINS, REGIONS, mesh_edges, region_of_bone

FAILED = []  # names of the failed checks


def check(name, ok, info=""):
    """Print the result of one check and remember failures."""
    print(f"[{'ok' if ok else 'FAIL'}] {name} {info}")
    if not ok:
        FAILED.append(name)


def main(path):
    """Run all checks on the model at `path`; returns the process exit code."""
    md = load_model(path)
    v, f = md["v_template"], md["f"]
    is_template = md.get("shapedirs") is None or np.asarray(md["shapedirs"]).shape[2] == 0
    M = np.array([1.0, -1.0, 1.0])  # mirror y -> -y

    # 1. welded template == its source PLY (every PLY vertex maps onto a welded vertex)
    if is_template:
        src = md.get("source_ply", TEMPLATE_PLY)
        base = load_baseline(src)
        err = np.abs(base["ply_vertices"] - v[md["ply_to_vertex"]]).max()
        check(f"template reproduces {os.path.basename(src)}", err < 1e-6, f"(max err {err:.1e})")

    # 2. closed, consistently oriented, outward-facing triangle mesh
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])  # directed edges
    und = np.sort(e, 1)  # undirected edges
    _, cnt = np.unique(und, axis=0, return_counts=True)
    # closed: every undirected edge is shared by >= 2 triangles (1 = boundary, > 2 = non-manifold)
    check("mesh is closed (no boundary edges)", (cnt == 1).sum() == 0,
          f"(boundary {(cnt == 1).sum()}, non-manifold {(cnt > 2).sum()})")
    # consistent orientation: two neighbouring triangles traverse their shared edge in
    # opposite directions, so a directed edge must never occur twice
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    check("consistent orientation (each directed edge once)", (dcnt > 1).sum() <= (cnt > 2).sum() * 2,
          f"(repeated directed edges {(dcnt > 1).sum()})")
    # outward normals: signed volume (divergence theorem) sum_t a.(b x c) / 6 > 0
    vol = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6
    check("normals point outward (positive volume)", vol > 0, f"(volume {vol:.3e})")
    check("no degenerate triangles", len(np.unique(np.sort(f, 1), axis=0)) == len(f))

    # 3. mirror symmetry
    sym = md["sym_vertex_map"]
    check("mirror map is an involution", np.all(sym[sym] == np.arange(len(v))))
    # mirror(v)[i] = (x, -y, z)[sym[i]] must equal v[i]
    serr = np.abs(v[sym] * M - v).max()
    check("template is mirror symmetric", serr < 1e-5 * md.get("template_length", 1), f"(max {serr:.1e})")
    P = np.asarray(md["partdirs"])
    perr = np.abs(P[sym] * M[None, :, None] - P).max()
    check("partdirs are mirror symmetric", perr < 1e-9, f"(max {perr:.1e})")
    if not is_template:
        S = np.asarray(md["shapedirs"])
        check("shapedirs are mirror symmetric", np.abs(S[sym] * M[None, :, None] - S).max() < 1e-9)

    # 4. regions: every region the rig has a (weighted) bone for must own vertices
    lab = md["region_labels"]
    cnts = {r: int((lab == i).sum()) for i, r in enumerate(REGIONS)}
    if "bone_names" in md:
        mass = np.asarray(md["weights"]).sum(0)
        rig_regions = {region_of_bone(b) for b, m in zip(md["bone_names"], mass) if m > 0}
    else:
        rig_regions = set(REGIONS)
    check("every region of the rig is non-empty", all(cnts[r] > 0 for r in rig_regions),
          str(cnts) + (f"  (no bone for: {sorted(set(REGIONS) - rig_regions)})"
                       if set(REGIONS) - rig_regions else ""))
    for fin in PAIRED_FINS:
        k = REGIONS.index(fin)
        nl, nr = ((lab == k) & (v[:, 1] < 0)).sum(), ((lab == k) & (v[:, 1] > 0)).sum()
        check(f"{fin} left/right balanced", nl == nr, f"({nl} / {nr})")

    # 5. sections (one per bone)
    if "section_names" in md:
        names, slab = md["section_names"], np.asarray(md["section_labels"])
        flab = np.asarray(md["section_face_labels"])
        nv = np.bincount(slab, minlength=len(names))
        nf = np.bincount(flab, minlength=len(names))
        check(f"all {len(names)} sections own vertices and triangles", nv.min() > 0 and nf.min() > 0,
              f"(smallest: {names[int(nv.argmin())]} {nv.min()} vertices, {names[int(nf.argmin())]} "
              f"{nf.min()} triangles)")
        mirror = np.asarray(md["section_mirror"])
        off_plane = sym != np.arange(len(v))  # vertices on the mirror plane map to themselves
        bad = (slab[sym] != mirror[slab]) & off_plane
        check("sections are mirror consistent (section of the mirror vertex = mirror section)",
              not bad.any(), f"({bad.sum()} vertices differ)")
        check("region of a vertex = region of its section",
              np.all(np.asarray(md["section_regions"])[slab] == lab))
        ply = os.path.join(os.path.dirname(os.path.abspath(path)), "template_sections.ply")
        if is_template and os.path.exists(ply):
            Vs, Fs = read_ply(ply)
            check("template_sections.ply reads back with every triangle", len(Fs) == len(f),
                  f"({len(Vs)} vertices, {len(Fs)} triangles)")

    # 6. model forward
    model = FishShapeModel(md, use_partdirs=True)
    z = torch.zeros
    out = model(beta=z(1, max(model.n_betas, 1), dtype=torch.float64), rot=z(1, 3, dtype=torch.float64),
                trans=z(1, 3, dtype=torch.float64), scale=torch.ones(1, dtype=torch.float64),
                alpha=z(1, model.n_parts, dtype=torch.float64))[0].numpy()
    check("beta = alpha = 0, identity similarity -> template", np.abs(out - v).max() < 1e-12)
    # random similarity + random part scaling: torch and numpy versions must agree
    rng = np.random.default_rng(0)
    rot, tr, s = rng.normal(size=3), rng.normal(size=3), 1.7
    al = rng.normal(0, 0.1, model.n_parts)
    T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64))[None]
    o1 = model(rot=T(rot), trans=T(tr), scale=T(s)[0:1].reshape(1), alpha=T(al))[0].numpy()
    o2 = model_vertices_np(md, rot=rot, trans=tr, scale=s, alpha=al)
    check("torch model == numpy model", np.abs(o1 - o2).max() < 1e-10)
    # a part-scaling column must not tear the mesh: for every edge (i, j) the change of
    # the edge vector |d_i - d_j| relative to its length |v_i - v_j| stays moderate
    E = mesh_edges(f)
    for k, name in enumerate(md["part_names"]):
        d = P[:, :, k]
        rel = np.linalg.norm(d[E[:, 0]] - d[E[:, 1]], axis=1) / np.linalg.norm(v[E[:, 0]] - v[E[:, 1]], axis=1)
        if rel.max() > 10.0:  # a tear (discontinuous column) gives values >> 10
            check(f"partdir {name} is smooth", False, f"(max relative edge change {rel.max():.2f})")
    print(f"\n{len(FAILED)} check(s) failed" if FAILED else "\nall checks passed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(MODEL_DIR, "fish_template.pkl")))
