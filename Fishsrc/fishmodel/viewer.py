"""
Interactive PCA viewer: packs the shape model into fishmodel/pca_viewer.html.

The page is a self-contained WebGL viewer (no libraries): one slider per principal
component, the training fish as presets, a draggable beta plane, and the vertices
coloured by template region (as in the PNGs), by region + axial bands, or by the
displacement from the mean. It evaluates the model itself in the browser:

    v = v_template + sum_k beta_k shapedirs[:, :, k]

so it needs only the mean, the shape directions, the faces and the region labels.

Data format (JSON, binary arrays as base64 little-endian):
    mean       float32 (V, 3)       v_template
    shapedirs  float32 (K, V, 3)    shapedirs transposed so that each PC is contiguous
    faces      uint32  (F, 3)
    labels     uint8   (V,)         region_labels (indices into region_names)
plus explained variance, sigma, the training fish and their betas, the body length,
and disp_vmax: the top of the displacement colour scale (2 x the largest 99th
percentile of a single PC's 1-sigma displacement, in % of body length).
"""
import base64
import json
import os

import numpy as np

from .viz import REGION_HEX

TEMPLATE = os.path.join(os.path.dirname(__file__), "pca_viewer.html")
MARKER = "<!--MODEL-DATA-->"  # where write_viewer inlines the data


def _b64(a, dtype):
    """Array -> base64 of its raw little-endian bytes in the given dtype."""
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def viewer_data(md):
    """The model as a JSON-serialisable dict for pca_viewer.html (see module docstring)."""
    v = np.asarray(md["v_template"], dtype=np.float64)
    S = np.asarray(md["shapedirs"], dtype=np.float64)  # (V, 3, K)
    K = S.shape[2]
    L = float(md["mean_body_length"])
    disp = 100 * np.linalg.norm(S, axis=1) / L  # (V, K) % of body length per +1 sigma
    vmax = 2 * max(float(np.percentile(disp[:, k], 99)) for k in range(K)) if K else 1.0
    return {
        "V": int(len(v)), "F": int(len(md["f"])), "K": int(K),
        "region_names": [str(n) for n in md["region_names"]],
        "region_colors": REGION_HEX,
        "explained": np.round(np.asarray(md["explained_variance_ratio"], dtype=float), 6).tolist(),
        "sigma": np.round(np.asarray(md["shape_sigma"], dtype=float), 8).tolist(),
        "train_names": [str(n) for n in md.get("train_names", [])],
        "train_betas": np.round(np.asarray(md.get("train_betas", np.zeros((0, K))), dtype=float), 6).tolist(),
        "mean_body_length": L,
        "disp_vmax": vmax,
        "mean": _b64(v, "<f4"),
        "shapedirs": _b64(S.transpose(2, 0, 1), "<f4"),
        "faces": _b64(md["f"], "<u4"),
        "labels": _b64(md["region_labels"], "u1"),
    }


def write_viewer(out_dir, md):
    """Write the viewer for model `md` into out_dir.

    pca_viewer.html  stand-alone page with the data inlined: open it straight from disk
    fish_pca.json    the same data as a file; the template page (fishmodel/pca_viewer.html)
                     loads it from next to itself when the data is not inlined (hosting)

    Returns the path of pca_viewer.html.
    """
    data = json.dumps(viewer_data(md), separators=(",", ":"))
    with open(os.path.join(out_dir, "fish_pca.json"), "w", encoding="ascii") as fh:
        fh.write(data)
    with open(TEMPLATE, encoding="utf-8") as fh:
        page = fh.read()
    blob = '<script type="application/json" id="fish-model">' + data.replace("</", "<\\/") + "</script>"
    head = ('<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')
    path = os.path.join(out_dir, "pca_viewer.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(head + page.replace(MARKER, blob))
    return path
