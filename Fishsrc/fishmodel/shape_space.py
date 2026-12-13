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

All shapes share the template's vertex order (that is what the registration
provides), so a shape is simply a (V, 3) array and vertex i means the same point
of the fish in every shape.
"""
import numpy as np

from ._smal import kabsch, pca_frame
from .template import build_partdirs, vertex_areas

MIRROR = np.array([1.0, -1.0, 1.0])  # reflection y -> -y about the sagittal plane


def body_length(v, fin_mask):
    """Length of the fish body without fins (and without the tail fin):
    extent of the non-fin vertices along their major principal axis.
    Fins are excluded because their shape (e.g. a forked vs a rounded tail fin)
    would distort what we call the "size" of the fish."""
    b = v[~fin_mask]
    c, E = pca_frame(b)
    q = (b - c) @ E[:, 0]
    return float(q.max() - q.min())


def symmetrize(v, sym):
    """Average a shape with its mirror image:
        v_sym[i] = 1/2 ( v[i] + (x, -y, z)[sym[i]] )
    The result is exactly symmetric about y = 0; left/right asymmetries of a scan
    (noise, a slightly bent specimen) are removed."""
    return 0.5 * (v + v[sym] * MIRROR)


def normalize_shapes(shapes, md, n_iter=10):
    """Bring a list of shapes into one common frame and size.

    1. Size: scale shape n by  L0 / body_length(shape n),  L0 = template body length.
    2. First alignment: weighted Kabsch of each shape's body vertices onto the
       template's body vertices (weights = vertex areas, so the dense head does not
       dominate):  min_{R,t} sum_i a_i |R v_i + t - template_i|^2.
    3. Generalised Procrustes analysis, n_iter rounds:
           mean = average of the current shapes
           every shape <- Kabsch-aligned (rotation + translation) to the mean
       so that no single fish (e.g. the template) is favoured as the reference.
    4. Align the final mean back to the template frame (keeps the x/y/z conventions:
       head at -x, back at +z, mirror plane y = 0), apply that transform to all
       shapes, and symmetrise every shape.

    Parameters
    ----------
    shapes : list of (V, 3) arrays (canonical registrations, any size)
    md     : template model dict (v_template, fin_mask, vertex_area, sym_vertex_map)
    n_iter : GPA iterations

    Returns (list of normalised (V, 3) shapes, L0).
    """
    fin = np.asarray(md["fin_mask"])
    body = ~fin
    w = np.asarray(md["vertex_area"])[body]
    T = np.asarray(md["v_template"])
    L0 = body_length(T, fin)
    out = []
    for v in shapes:
        v = v * (L0 / body_length(v, fin))  # (1) same body length as the template
        R, t = kabsch(v[body], T[body], w)  # (2) first guess: template frame
        out.append(v @ R.T + t)
    for _ in range(n_iter):  # (3) generalised Procrustes
        mean = np.mean(out, 0)
        new = []
        for v in out:
            R, t = kabsch(v[body], mean[body], w)
            new.append(v @ R.T + t)
        out = new
    mean = np.mean(out, 0)
    R, t = kabsch(mean[body], T[body], w)  # (4) the mean in the template frame
    sym = np.asarray(md["sym_vertex_map"])
    return [symmetrize(v @ R.T + t, sym) for v in out], L0


def pca(shapes, var_tol=1e-12):
    """Principal component analysis of N shapes in correspondence.

        X   : (N, 3V)  every shape flattened  [x0, y0, z0, x1, ...]
        mu  : mean of the rows of X
        X - mu = U S V^T                         (thin SVD)
        var_k = S_k^2 / (N - 1)                  variance along component k
        keep the K components with var_k > var_tol * sum(var)   (K <= N - 1)
        sigma_k = sqrt(var_k)
        shapedirs[:, :, k] = sigma_k * (row k of V^T), reshaped to (V, 3)
        betas = U[:, :K] * sqrt(N - 1)

    With these conventions  X - mu = betas @ shapedirs  holds exactly (because
    U S V^T = (U sqrt(N-1)) (S / sqrt(N-1)) V^T), and every column of `betas` has
    mean 0 and variance 1 over the training fish, so beta ~ N(0, 1) describes a
    "typical" fish and beta_k = +-2 means +-2 standard deviations (SMAL convention).

    Parameters
    ----------
    shapes  : (N, V, 3) or list of (V, 3)
    var_tol : relative variance below which a component is dropped

    Returns
    -------
    mean (V, 3), shapedirs (V, 3, K), betas (N, K), sigma (K,),
    explained (K,) = var_k / total variance
    """
    X = np.asarray(shapes).reshape(len(shapes), -1)
    N = len(X)
    mean = X.mean(0)
    if N < 2:  # a single shape: no variation to model
        V = X.shape[1] // 3
        return mean.reshape(V, 3), np.zeros((V, 3, 0)), np.zeros((N, 0)), np.zeros(0), np.zeros(0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    var = S ** 2 / (N - 1)
    K = int((var > var_tol * max(var.sum(), 1e-300)).sum())
    sigma = np.sqrt(var[:K])
    V = X.shape[1] // 3
    shapedirs = (Vt[:K] * sigma[:, None]).reshape(K, V, 3).transpose(1, 2, 0)  # (V, 3, K)
    betas = U[:, :K] * np.sqrt(N - 1)
    return mean.reshape(V, 3), shapedirs, betas, sigma, var[:K] / var.sum()


def build_model(md_template, names, shapes):
    """Full model dict from raw canonical shapes (template frame, any size).

    normalize_shapes -> pca, then a copy of the template dict with:
        v_template               = PCA mean (size-normalised, symmetric)
        shapedirs                = (V, 3, K) PCA directions (scaled by sigma)
        shape_sigma              = (K,) standard deviations
        explained_variance_ratio = (K,)
        partdirs, part_names     = analytic basis REBUILT on the mean shape
                                   (so it can be used to register new scans)
        vertex_area              = recomputed on the mean
        train_names, train_betas = the training fish and their betas (N, K)
        train_shapes             = (N, V, 3) normalised training shapes
        mean_body_length         = L0 (template body length, the normalised size)
        template_length          = x extent of the mean (incl. fins)
    Labels, masks, edges, mirror map and UVs are unchanged: the topology never changes.

    Parameters
    ----------
    md_template : template model dict (fish_template.pkl)
    names       : list of N fish names
    shapes      : list of N (V, 3) canonical shapes

    Returns the model dict.
    """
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
