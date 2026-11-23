"""
Learning the shape space from registered fish (the SMAL recipe without pose):

  1. canonical shapes: every registration brought back to the template frame
     (registered_rest = R^T (Y - t) / s); the baseline fish itself is one more sample;
  2. size: every shape rescaled to the template body length (fins excluded), so that
     PCA models proportions, not size (size is the model's explicit scale);
  3. generalised Procrustes (rigid, area-weighted, body vertices) and alignment of the
     mean to the template frame;
  4. symmetrisation  v <- (v + mirror(v)) / 2  with the template's vertex mirror map;
  5. PCA: v_template = mean, shapedirs[:, :, k] = sigma_k * pc_k, so beta ~ N(0, 1).
"""
import numpy as np

from ._smal import kabsch, pca_frame
from .template import build_partdirs, vertex_areas

MIRROR = np.array([1.0, -1.0, 1.0])


def body_length(v, fin_mask):
    b = v[~fin_mask]
    c, E = pca_frame(b)
    q = (b - c) @ E[:, 0]
    return float(q.max() - q.min())


def symmetrize(v, sym):
    return 0.5 * (v + v[sym] * MIRROR)


def normalize_shapes(shapes, md, n_iter=10):
    """Size-normalise, Procrustes-align (to each other, then to the template) and symmetrise."""
    fin = np.asarray(md["fin_mask"])
    body = ~fin
    w = np.asarray(md["vertex_area"])[body]
    T = np.asarray(md["v_template"])
    L0 = body_length(T, fin)
    out = []
    for v in shapes:
        v = v * (L0 / body_length(v, fin))
        R, t = kabsch(v[body], T[body], w)  # first guess: template frame
        out.append(v @ R.T + t)
    for _ in range(n_iter):
        mean = np.mean(out, 0)
        new = []
        for v in out:
            R, t = kabsch(v[body], mean[body], w)
            new.append(v @ R.T + t)
        out = new
    mean = np.mean(out, 0)
    R, t = kabsch(mean[body], T[body], w)
    sym = np.asarray(md["sym_vertex_map"])
    return [symmetrize(v @ R.T + t, sym) for v in out], L0


def pca(shapes, var_tol=1e-12):
    """shapes (N, V, 3) -> mean (V,3), shapedirs (V,3,K), betas (N,K), sigma (K,), explained (K,)."""
    X = np.asarray(shapes).reshape(len(shapes), -1)
    N = len(X)
    mean = X.mean(0)
    if N < 2:
        V = X.shape[1] // 3
        return mean.reshape(V, 3), np.zeros((V, 3, 0)), np.zeros((N, 0)), np.zeros(0), np.zeros(0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    var = S ** 2 / (N - 1)
    K = int((var > var_tol * max(var.sum(), 1e-300)).sum())
    sigma = np.sqrt(var[:K])
    V = X.shape[1] // 3
    shapedirs = (Vt[:K] * sigma[:, None]).reshape(K, V, 3).transpose(1, 2, 0)
    betas = U[:, :K] * np.sqrt(N - 1)
    return mean.reshape(V, 3), shapedirs, betas, sigma, var[:K] / var.sum()


def build_model(md_template, names, shapes):
    """Full model dict from raw canonical shapes (template frame, any size)."""
    norm, L0 = normalize_shapes(shapes, md_template)
    mean, shapedirs, betas, sigma, explained = pca(norm)
    md = dict(md_template)
    labels = np.asarray(md["region_labels"])
    # the analytic basis is rebuilt on the mean shape (used when registering new scans)
    partdirs, part_names = build_partdirs(mean, labels, np.asarray(md["region_masks"]),
                                          np.asarray(md["edges"]), np.asarray(md["sym_vertex_map"]))
    md.update({
        "v_template": mean,
        "shapedirs": shapedirs,
        "shape_sigma": sigma,
        "explained_variance_ratio": explained,
        "partdirs": partdirs,
        "part_names": part_names,
        "vertex_area": vertex_areas(mean, np.asarray(md["f"])),
        "train_names": list(names),
        "train_betas": betas,
        "train_shapes": np.asarray(norm),
        "mean_body_length": L0,
        "template_length": float(mean[:, 0].max() - mean[:, 0].min()),
    })
    return md
