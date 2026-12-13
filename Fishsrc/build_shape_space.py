"""
Step 3: learn the SMAL-style shape space (PCA) from the registered scans + the baseline.

    python Fishsrc/build_shape_space.py [--no-baseline] [--loo]

Reads  Fishsrc/results/<scan>/params.pkl  (from register_scans.py) and writes
    Fishsrc/models/fish_model.pkl          the model (v_template = mean, shapedirs, ...)
    Fishsrc/results/shape_space/*.ply      mean, every PC at -2/+2 sigma, training fish
    Fishsrc/results/shape_space/pcs.png    preview of the principal components
    Fishsrc/results/shape_space/loo.csv    (--loo) leave-one-out generalisation
--loo: for every scan, rebuild the PCA without it and fit the held-out scan with
(similarity + betas only, no free-form stage); the error says how well the shape
space generalises to an unseen species.

The model:  v = v_template + sum_k beta_k shapedirs[:, :, k],  beta ~ N(0, 1);
with N training fish there are at most N - 1 components (see shape_space.pca).
"""
import argparse
import csv
import os
import pickle

import numpy as np

from fishmodel import MODEL_DIR, RESULT_DIR
from fishmodel.io import load_model, read_mesh, save_model, write_ply
from fishmodel.model import model_vertices_np
from fishmodel.register import FishRegistration
from fishmodel.shape_space import build_model
from fishmodel.viz import preview
from register_scans import fit_matches_template, scan_list


def load_registrations(md):
    """Canonical registered shapes of all scans registered to the template `md`.

    Returns (names, shapes, paths): shapes[i] = registered_rest (V, 3) of scan i, i.e.
    the registration in the template frame with the fitted similarity removed;
    paths maps name -> scan PLY path (needed for the leave-one-out refits).
    Registrations made with an earlier template (other vertex order) are skipped."""
    names, shapes, paths = [], [], {}
    for name, path in scan_list([]):
        p = os.path.join(RESULT_DIR, name, "params.pkl")
        if not os.path.exists(p):
            print(f"  (skipping {name}: not registered yet - run register_scans.py)")
            continue
        with open(p, "rb") as fh:
            fit = pickle.load(fh)
        if not fit_matches_template(fit, md):
            print(f"  (skipping {name}: registered to another template - run register_scans.py)")
            continue
        names.append(name)
        shapes.append(fit["registered_rest"])
        paths[name] = path
    return names, shapes, paths


def main():
    """Build and save the PCA model, write meshes / previews, optionally run leave-one-out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-baseline", action="store_true",
                    help="do not add the template fish (RainbowTrout) itself as a sample")
    ap.add_argument("--loo", action="store_true", help="leave-one-out evaluation")
    args = ap.parse_args()
    tmpl = load_model(os.path.join(MODEL_DIR, "fish_template.pkl"))
    names, shapes, paths = load_registrations(tmpl)
    if not args.no_baseline:  # the template is a fish too: one more training shape
        names = [tmpl.get("template_name") or "template"] + names
        shapes = [np.asarray(tmpl["v_template"])] + shapes
    if len(shapes) < 2:
        raise SystemExit("need at least two shapes (register some scans first)")
    md = build_model(tmpl, names, shapes)  # normalise, Procrustes, symmetrise, PCA
    save_model(os.path.join(MODEL_DIR, "fish_model.pkl"), md)
    K = md["shapedirs"].shape[2]
    print(f"shape space from {len(names)} fish {names}: {K} components, explained variance "
          f"{np.round(md['explained_variance_ratio'], 3).tolist()}")
    for n, b in zip(names, md["train_betas"]):
        print(f"  {n:20s} betas {np.round(b, 2).tolist()}")
    print("saved", os.path.join(MODEL_DIR, "fish_model.pkl"))

    # ---- meshes: mean, training fish (reconstructed from their betas), PCs at +-2 sigma
    out = os.path.join(RESULT_DIR, "shape_space")
    os.makedirs(out, exist_ok=True)
    f = md["f"]
    write_ply(os.path.join(out, "mean.ply"), md["v_template"], f)
    for n, b in zip(names, md["train_betas"]):
        write_ply(os.path.join(out, f"train_{n}.ply"), model_vertices_np(md, beta=b), f)
    panels = [("mean", "mesh", (md["v_template"], f))]
    for k in range(K):
        for sgn in (-2, 2):
            beta = np.zeros(K)
            beta[k] = sgn  # v = mean +- 2 sigma_k pc_k
            v = model_vertices_np(md, beta=beta)
            write_ply(os.path.join(out, f"pc{k + 1}_{'plus' if sgn > 0 else 'minus'}2sigma.ply"), v, f)
            panels.append((f"PC{k + 1} {sgn:+d} sigma", "mesh", (v, f)))
    preview(os.path.join(out, "pcs.png"), panels, views=("side", "top"),
            title="fish shape space: mean and principal components (size normalised)")
    print("meshes and pcs.png ->", out)

    # ---- leave-one-out: how well does the space describe a fish it has never seen?
    if args.loo:
        rows = []
        for i, name in enumerate(names):
            if name not in paths:
                continue  # the baseline has no scan to fit
            others = [j for j in range(len(names)) if j != i]
            md_i = build_model(tmpl, [names[j] for j in others], [shapes[j] for j in others])
            V, F = read_mesh(paths[name])
            # S0 + S1 with the PCA basis (similarity + betas), no free-form stage
            fit = FishRegistration(md_i, V, F, basis="shapedirs", verbose=False).run(nonrigid=False)
            with open(os.path.join(RESULT_DIR, name, "params.pkl"), "rb") as fh:
                ref = pickle.load(fh)
            row = {"held_out": name, "n_betas": md_i["shapedirs"].shape[2],
                   "loo_chamfer_rel": fit["metrics"]["chamfer_rel"],
                   "loo_scan_within_1pct": fit["metrics"]["scan_within_1pct"],
                   # references from the registration: 16-column part basis, and full ARAP
                   "partdirs_chamfer_rel": ref["coarse_metrics"]["chamfer_rel"],
                   "registered_chamfer_rel": ref["metrics"]["chamfer_rel"]}
            rows.append(row)
            print("  LOO " + "  ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                       for k, v in row.items()), flush=True)
        if rows:
            with open(os.path.join(out, "loo.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
