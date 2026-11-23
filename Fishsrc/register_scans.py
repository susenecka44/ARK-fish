"""
Step 2: register the fish template to every scan in FishModels/PlyModels.

    python Fishsrc/register_scans.py [name filters ...] [--force] [--samples 20000]

For each scan <name> it writes Fishsrc/results/<name>/:
    params.pkl              similarity (R, t, scale), alpha, metrics, diagnostics
    coarse.ply              S1 result (similarity + part scaling), scan frame
    registered.ply          S2 result (template topology), scan frame
    registered_rest.ply     registered shape in the canonical frame (input to the PCA)
    registered_error.ply    registered mesh coloured by distance to the scan
                            (blue 0 -> red >= 2 % of the fish length)
    preview.png             scan / coarse / registered / error, side and top views
and Fishsrc/results/summary.csv (one row per registered scan).
Finished scans are skipped (use --force to redo), so the script can be resumed.
"""
import argparse
import csv
import glob
import os
import pickle
import time

import numpy as np

from fishmodel import MODEL_DIR, PLY_DIR, RESULT_DIR
from fishmodel._smal import sample_surface
from fishmodel.io import error_colors, load_model, read_ply, write_ply, write_ply_colors
from fishmodel.register import FishRegistration
from fishmodel.viz import preview

EXCLUDE = {"BaselineFish"}


def make_preview(md, name, V, F, fit):
    """results/<name>/preview.png: scan | coarse | registered | error, side and top views."""
    P, N, _ = sample_surface(V, F, 200000, seed=0)
    f = md["f"]
    err = error_colors(fit["vertex_error_rel"], 0.02)
    m = fit["metrics"]
    preview(os.path.join(RESULT_DIR, name, "preview.png"),
            [("scan", "points", (P, N)),
             ("coarse (similarity + part scaling)", "mesh", (fit["coarse"], f)),
             ("registered (ARAP)", "mesh", (fit["registered"], f)),
             ("distance to scan (red >= 2 % length)", "mesh", (fit["registered"], f, err))],
            title=f"{name}: chamfer {m['chamfer_rel']:.2%} of length, "
                  f"scan within 1 %: {m['scan_within_1pct']:.1%}")


def scan_list(filters):
    out = []
    for p in sorted(glob.glob(os.path.join(PLY_DIR, "*.ply"))):
        name = os.path.splitext(os.path.basename(p))[0]
        if name in EXCLUDE or (filters and not any(f.lower() in name.lower() for f in filters)):
            continue
        out.append((name, p))
    return out


def register_one(md, name, path, n_samples, force):
    odir = os.path.join(RESULT_DIR, name)
    os.makedirs(odir, exist_ok=True)
    opkl = os.path.join(odir, "params.pkl")
    if os.path.exists(opkl) and not force:
        with open(opkl, "rb") as fh:
            print(f"[{name}] already registered (use --force to redo)")
            fit = pickle.load(fh)
        if not os.path.exists(os.path.join(odir, "preview.png")):
            make_preview(md, name, *read_ply(path), fit)
        return fit
    t0 = time.time()
    V, F = read_ply(path)
    print(f"[{name}] {len(V)} vertices, {len(F)} faces, loaded in {time.time() - t0:.1f}s", flush=True)
    reg = FishRegistration(md, V, F, n_samples=n_samples, verbose=True)
    fit = reg.run(tag=f"{name} ")
    f = md["f"]
    write_ply(os.path.join(odir, "coarse.ply"), fit["coarse"], f)
    write_ply(os.path.join(odir, "registered.ply"), fit["registered"], f)
    write_ply(os.path.join(odir, "registered_rest.ply"), fit["registered_rest"], f)
    write_ply_colors(os.path.join(odir, "registered_error.ply"), fit["registered"], f,
                     error_colors(fit["vertex_error_rel"], 0.02))
    fit.pop("log", None)
    fit["name"] = name
    with open(opkl, "wb") as fh:
        pickle.dump(fit, fh)
    make_preview(md, name, V, F, fit)
    m = fit["metrics"]
    print(f"[{name}] done in {fit['time']:.0f}s  scale {fit['scale']:.3f}  chamfer_rel "
          f"{fit['coarse_metrics']['chamfer_rel']:.2e} (coarse) -> {m['chamfer_rel']:.2e}  "
          f"scan within 1%: {m['scan_within_1pct']:.1%}", flush=True)
    return fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("filters", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--samples", type=int, default=20000)
    args = ap.parse_args()
    md = load_model(os.path.join(MODEL_DIR, "fish_template.pkl"))
    for name, path in scan_list(args.filters):
        register_one(md, name, path, args.samples, args.force)
    # summary over everything registered so far
    rows = []
    for name, _ in scan_list([]):
        p = os.path.join(RESULT_DIR, name, "params.pkl")
        if not os.path.exists(p):
            continue
        with open(p, "rb") as fh:
            fit = pickle.load(fh)
        row = {"name": name, "time_s": round(fit["time"], 1), "scale": fit["scale"],
               "coarse_chamfer_rel": fit["coarse_metrics"]["chamfer_rel"]}
        row.update(fit["metrics"])
        rows.append(row)
    if rows:
        with open(os.path.join(RESULT_DIR, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"summary of {len(rows)} scan(s) -> {os.path.join(RESULT_DIR, 'summary.csv')}")


if __name__ == "__main__":
    main()
