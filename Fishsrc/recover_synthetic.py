"""
Synthetic parameter recovery (the fish counterpart of the SMAL experiment):
make fish from the template with random part-scaling alpha, a random similarity
transform and (optionally) a smooth tail bend, register the template to the
*surface only*, and compare with the known ground truth.

    python Fishsrc/recover_synthetic.py [--n 3] [--bend] [--seed 0] [--rigid-only]

The synthetic "scan" has the template topology, but the registration never uses
vertex order; correspondences are only used to compute the errors.
"""
import argparse
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation

from fishmodel import MODEL_DIR, RESULT_DIR
from fishmodel.io import load_model, write_ply
from fishmodel.register import FishRegistration


def make_fish(md, rng, bend):
    P = md["partdirs"]
    alpha = np.clip(rng.normal(0, 0.12, P.shape[2]), -0.3, 0.3)
    v = md["v_template"] + P @ alpha
    if bend:  # smooth lateral tail bend, tail tip displaced by ~10-20 % of the length
        L = md["template_length"]
        x0 = v[:, 0].min() + 0.45 * L
        u = np.clip(v[:, 0] - x0, 0, None) / (v[:, 0].max() - x0)
        ang = rng.choice([-1, 1]) * rng.uniform(0.3, 0.6) * u ** 2  # bending angle grows to the tail
        y0 = v[:, 1].copy()
        v[:, 1] = y0 * np.cos(ang) + (v[:, 0] - x0).clip(0) * np.sin(ang)
        v[:, 0] = np.where(u > 0, x0 + (v[:, 0] - x0) * np.cos(ang) - y0 * np.sin(ang), v[:, 0])
    s = float(np.exp(rng.uniform(np.log(0.2), np.log(3.0))))
    R = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
    t = rng.normal(0, 0.5, 3)
    return s * v @ R.T + t, alpha, R, t, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bend", action="store_true", help="add a tail bend (pose-like deformation)")
    ap.add_argument("--rigid-only", action="store_true", help="skip the non-rigid stage")
    args = ap.parse_args()
    md = load_model(os.path.join(MODEL_DIR, "fish_template.pkl"))
    out_dir = os.path.join(RESULT_DIR, "synthetic")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(args.n):
        V, alpha, R, t, s = make_fish(md, rng, args.bend)
        L = s * md["template_length"]
        t0 = time.time()
        reg = FishRegistration(md, V, md["f"], verbose=True, seed=i)
        fit = reg.run(nonrigid=not args.rigid_only, tag=f"syn{i} ")
        rot_err = np.degrees(Rotation.from_matrix(fit["R"].T @ R).magnitude())
        row = {"i": i, "time_s": time.time() - t0,
               "scale_err_rel": abs(fit["scale"] / s - 1), "rot_err_deg": rot_err,
               "alpha_rmse": float(np.sqrt(np.mean((fit["alpha"] - alpha) ** 2))),
               "v2v_coarse_rel": np.linalg.norm(fit["coarse"] - V, axis=1).mean() / L,
               "chamfer_coarse_rel": fit["coarse_metrics"]["chamfer_rel"]}
        if not args.rigid_only:
            row["v2v_registered_rel"] = np.linalg.norm(fit["registered"] - V, axis=1).mean() / L
            row["chamfer_registered_rel"] = fit["metrics"]["chamfer_rel"]
            write_ply(os.path.join(out_dir, f"syn{i}_registered.ply"), fit["registered"], md["f"])
        write_ply(os.path.join(out_dir, f"syn{i}_target.ply"), V, md["f"])
        write_ply(os.path.join(out_dir, f"syn{i}_coarse.ply"), fit["coarse"], md["f"])
        rows.append(row)
        print("  " + "  ".join(f"{k} {v:.3g}" for k, v in row.items()), flush=True)
    print("\nmean over", len(rows), "fish:")
    for k in rows[0]:
        if k != "i":
            print(f"  {k:24s} {np.mean([r[k] for r in rows]):.4g}")


if __name__ == "__main__":
    main()
