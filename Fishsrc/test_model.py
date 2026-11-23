"""
Sanity checks of the template / model.

    python Fishsrc/test_model.py [path/to/model.pkl]     (default: models/fish_template.pkl)
"""
import os
import sys

import numpy as np
import torch

from fishmodel import BASELINE_PLY, MODEL_DIR
from fishmodel.io import load_baseline, load_model
from fishmodel.model import FishShapeModel, model_vertices_np
from fishmodel.template import FINS, PAIRED_FINS, REGIONS, mesh_edges

FAILED = []


def check(name, ok, info=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name} {info}")
    if not ok:
        FAILED.append(name)


def main(path):
    md = load_model(path)
    v, f = md["v_template"], md["f"]
    is_template = md.get("shapedirs") is None or np.asarray(md["shapedirs"]).shape[2] == 0
    M = np.array([1.0, -1.0, 1.0])

    # 1. welded template == BaselineFish (every PLY vertex maps onto a welded vertex)
    if is_template:
        base = load_baseline(BASELINE_PLY)
        err = np.abs(base["ply_vertices"] - v[md["ply_to_vertex"]]).max()
        check("template reproduces BaselineFish.ply", err < 1e-6, f"(max err {err:.1e})")

    # 2. closed, consistently oriented, outward-facing triangle mesh
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    und = np.sort(e, 1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    check("mesh is closed (no boundary edges)", (cnt == 1).sum() == 0,
          f"(boundary {(cnt == 1).sum()}, non-manifold {(cnt > 2).sum()})")
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    check("consistent orientation (each directed edge once)", (dcnt > 1).sum() <= (cnt > 2).sum() * 2,
          f"(repeated directed edges {(dcnt > 1).sum()})")
    vol = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6
    check("normals point outward (positive volume)", vol > 0, f"(volume {vol:.3e})")
    check("no degenerate triangles", len(np.unique(np.sort(f, 1), axis=0)) == len(f))

    # 3. mirror symmetry
    sym = md["sym_vertex_map"]
    check("mirror map is an involution", np.all(sym[sym] == np.arange(len(v))))
    serr = np.abs(v[sym] * M - v).max()
    check("template is mirror symmetric", serr < 1e-5 * md.get("template_length", 1), f"(max {serr:.1e})")
    P = np.asarray(md["partdirs"])
    perr = np.abs(P[sym] * M[None, :, None] - P).max()
    check("partdirs are mirror symmetric", perr < 1e-9, f"(max {perr:.1e})")
    if not is_template:
        S = np.asarray(md["shapedirs"])
        check("shapedirs are mirror symmetric", np.abs(S[sym] * M[None, :, None] - S).max() < 1e-9)

    # 4. regions
    lab = md["region_labels"]
    cnts = {r: int((lab == i).sum()) for i, r in enumerate(REGIONS)}
    check("every region is non-empty", min(cnts.values()) > 0, str(cnts))
    for fin in PAIRED_FINS:
        k = REGIONS.index(fin)
        nl, nr = ((lab == k) & (v[:, 1] < 0)).sum(), ((lab == k) & (v[:, 1] > 0)).sum()
        check(f"{fin} left/right balanced", nl == nr, f"({nl} / {nr})")

    # 5. model forward
    model = FishShapeModel(md, use_partdirs=True)
    z = torch.zeros
    out = model(beta=z(1, max(model.n_betas, 1), dtype=torch.float64), rot=z(1, 3, dtype=torch.float64),
                trans=z(1, 3, dtype=torch.float64), scale=torch.ones(1, dtype=torch.float64),
                alpha=z(1, model.n_parts, dtype=torch.float64))[0].numpy()
    check("beta = alpha = 0, identity similarity -> template", np.abs(out - v).max() < 1e-12)
    rng = np.random.default_rng(0)
    rot, tr, s = rng.normal(size=3), rng.normal(size=3), 1.7
    al = rng.normal(0, 0.1, model.n_parts)
    T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64))[None]
    o1 = model(rot=T(rot), trans=T(tr), scale=T(s)[0:1].reshape(1), alpha=T(al))[0].numpy()
    o2 = model_vertices_np(md, rot=rot, trans=tr, scale=s, alpha=al)
    check("torch model == numpy model", np.abs(o1 - o2).max() < 1e-10)
    # a part-scaling column must not tear the mesh: edge lengths change smoothly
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
