"""
Demo, like SMAL's demo.py: load the fish model and save meshes.

    python Fishsrc/demo.py [--model Fishsrc/models/fish_model.pkl] [--n-random 5]

Writes to Fishsrc/results/demo/:
    mean.ply                 the mean fish (beta = 0)
    train_<name>.ply         each training fish, reconstructed from its betas
    random_<i>.ply           random fish, beta ~ N(0, 1)
    demo.png                 preview of all of the above
"""
import argparse
import os

import numpy as np

from fishmodel import MODEL_DIR, RESULT_DIR
from fishmodel.io import load_model, write_ply
from fishmodel.model import model_vertices_np
from fishmodel.viz import preview


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(MODEL_DIR, "fish_model.pkl"))
    ap.add_argument("--n-random", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    md = load_model(args.model)
    f = md["f"]
    K = md["shapedirs"].shape[2]
    out = os.path.join(RESULT_DIR, "demo")
    os.makedirs(out, exist_ok=True)
    print(f"model: {len(md['v_template'])} vertices, {len(f)} faces, {K} shape components")

    panels = []
    v = model_vertices_np(md)
    write_ply(os.path.join(out, "mean.ply"), v, f)
    panels.append(("mean", "mesh", (v, f)))
    for name, beta in zip(md.get("train_names", []), md.get("train_betas", [])):
        v = model_vertices_np(md, beta=beta)
        write_ply(os.path.join(out, f"train_{name}.ply"), v, f)
        panels.append((name, "mesh", (v, f)))
    rng = np.random.default_rng(args.seed)
    for i in range(args.n_random if K else 0):
        beta = rng.normal(size=K)
        v = model_vertices_np(md, beta=beta)
        write_ply(os.path.join(out, f"random_{i}.ply"), v, f)
        panels.append((f"random {i}", "mesh", (v, f)))
    cols = 4
    for r in range(0, len(panels), cols):
        preview(os.path.join(out, f"demo_{r // cols}.png"), panels[r:r + cols], views=("side", "top"))
    print("saved meshes and previews to", out)


if __name__ == "__main__":
    main()
