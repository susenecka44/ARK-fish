"""
Demo, like SMAL's demo.py: load the fish model and save meshes.

    python Fishsrc/demo.py [--model Fishsrc/models/fish_model.pkl] [--n-random 5]

Writes to Fishsrc/results/demo/:
    mean.ply                 the mean fish (beta = 0)
    train_<name>.ply         each training fish, reconstructed from its betas
    random_<i>.ply           random fish, beta ~ N(0, 1)
    demo_<j>.png             previews of all of the above, 4 per image

Every mesh is  v = v_template + sum_k beta_k shapedirs[:, :, k]  in the canonical
frame at the normalised size (scale 1, no rotation / translation).
"""
import argparse
import os

import numpy as np

from fishmodel import MODEL_DIR, RESULT_DIR
from fishmodel.io import load_model, write_ply
from fishmodel.model import model_vertices_np
from fishmodel.viz import preview, region_colors


def main():
    """Write the mean, the training fish and random fish as PLYs and PNG previews."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(MODEL_DIR, "fish_model.pkl"))
    ap.add_argument("--n-random", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    md = load_model(args.model)
    f = md["f"]
    K = md["shapedirs"].shape[2]  # number of shape components (betas)
    out = os.path.join(RESULT_DIR, "demo")
    os.makedirs(out, exist_ok=True)
    print(f"model: {len(md['v_template'])} vertices, {len(f)} faces, {K} shape components")

    # previews: every vertex coloured by its template body region (same vertex order in all shapes)
    rc = region_colors(md)
    panels = []
    v = model_vertices_np(md)  # beta = 0 -> the mean
    write_ply(os.path.join(out, "mean.ply"), v, f)
    panels.append(("mean", "mesh", (v, f, rc)))
    for name, beta in zip(md.get("train_names", []), md.get("train_betas", [])):
        v = model_vertices_np(md, beta=beta)  # reproduces the (normalised) training fish
        write_ply(os.path.join(out, f"train_{name}.ply"), v, f)
        panels.append((name, "mesh", (v, f, rc)))
    rng = np.random.default_rng(args.seed)
    for i in range(args.n_random if K else 0):
        beta = rng.normal(size=K)  # a random plausible fish: beta ~ N(0, I)
        v = model_vertices_np(md, beta=beta)
        write_ply(os.path.join(out, f"random_{i}.ply"), v, f)
        panels.append((f"random {i}", "mesh", (v, f, rc)))
    cols = 4
    for r in range(0, len(panels), cols):
        preview(os.path.join(out, f"demo_{r // cols}.png"), panels[r:r + cols], views=("side", "top"))
    print("saved meshes and previews to", out)


if __name__ == "__main__":
    main()
