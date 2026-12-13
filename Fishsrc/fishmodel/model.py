"""
Fish shape model: the shape part of SMAL plus an explicit similarity transform.

    v_shaped = v_template + B_S beta  [+ B_part alpha]          (rest shape)
    M        = s * R(rot) v_shaped + trans                      (world placement)

Symbols
-------
v_template : (V, 3) mean shape (or the rest-pose RainbowTrout itself before the PCA is built)
B_S        : shapedirs, (V, 3, K) PCA shape directions, already multiplied by the
             standard deviation of each component, so beta ~ N(0, 1)
beta       : (K,) PCA shape coefficients (SMAL's "betas")
B_part     : partdirs, (V, 3, 16) analytic part-scaling directions (template.py)
alpha      : (16,) relative part-scaling coefficients (used for registration)
rot        : (3,) axis-angle vector of the global rotation R about the origin of the
             template frame (the origin lies inside the fish)
s          : global scale. Fish are scanned at arbitrary sizes (here 0.05-0.34 m),
             SMAL keeps size inside its betas; we keep it separate so that the PCA
             only models proportions.
trans      : (3,) translation t

There is no skeleton / pose yet; the template topology is that of the RainbowTrout
mesh, so its rig (RainbowTrout_Skeleton, stored in the model as `skeleton`,
`bone_names`, `weights_blender`) can be added later (SMAL's J_regressor, weights,
kintree, posedirs).
"""
import numpy as np
import torch

from ._smal import rodrigues


class FishShapeModel(torch.nn.Module):
    """Differentiable (torch) fish shape model.

    Parameters
    ----------
    md           : model dict (fish_template.pkl or fish_model.pkl)
    n_betas      : use only the first n_betas PCA components (None = all)
    use_partdirs : also load the analytic basis so that `alpha` can be passed
    dtype, device: torch dtype / device of the buffers (float64 by default)
    """

    def __init__(self, md, n_betas=None, use_partdirs=False, dtype=torch.float64, device="cpu"):
        super().__init__()
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)
        V = len(md["v_template"])
        S = md.get("shapedirs")
        S = np.zeros((V, 3, 0)) if S is None else np.asarray(S)
        if n_betas is not None:
            S = S[:, :, :n_betas]
        P = np.asarray(md["partdirs"]) if use_partdirs else np.zeros((V, 3, 0))
        # buffers: constants that move with .to(device) but are not trained
        self.register_buffer("v_template", T(md["v_template"]))
        self.register_buffer("shapedirs", T(S))
        self.register_buffer("partdirs", T(P))
        self.n_betas, self.n_parts = S.shape[2], P.shape[2]
        self.faces = np.asarray(md["f"])

    def shape(self, beta=None, alpha=None):
        """Rest shape in the canonical (template) frame and normalised size.

            v = v_template + sum_k beta_k  shapedirs[:, :, k]
                           + sum_k alpha_k partdirs[:, :, k]

        Parameters
        ----------
        beta  : (N, >= n_betas) or None
        alpha : (N, n_parts) or None

        Returns
        -------
        (N, V, 3)  (N = 1 if neither beta nor alpha is given)
        """
        v = self.v_template[None]
        if beta is not None and self.n_betas:
            # einsum "vck,nk->nvc": for every fish n, vertex v, coordinate c: sum_k B[v,c,k] beta[n,k]
            v = v + torch.einsum("vck,nk->nvc", self.shapedirs, beta[:, :self.n_betas])
        if alpha is not None and self.n_parts:
            v = v + torch.einsum("vck,nk->nvc", self.partdirs, alpha)
        return v

    def forward(self, beta=None, rot=None, trans=None, scale=None, alpha=None):
        """Posed vertices  M = s * v_shaped @ R^T + t  (rotate, then scale, then translate).

        All arguments are batched (N = number of fish):
            beta (N, nb), rot (N, 3) axis-angle, trans (N, 3), scale (N,), alpha (N, np).
        Any argument may be None (= identity / zero).

        Returns (N, V, 3).
        """
        v = self.shape(beta, alpha)
        if rot is not None:
            # row-vector convention: v_i' = R v_i  <=>  V' = V R^T
            v = v @ rodrigues(rot).transpose(-1, -2)
        if scale is not None:
            v = v * scale[:, None, None]
        if trans is not None:
            v = v + trans[:, None, :]
        return v


def model_vertices_np(md, beta=None, rot=None, trans=None, scale=1.0, alpha=None):
    """Numpy version of FishShapeModel.forward for a single fish.

        v = v_template + shapedirs[:, :, :len(beta)] @ beta + partdirs @ alpha
        M = scale * v @ R(rot)^T + trans

    Parameters
    ----------
    md    : model dict
    beta  : (k,) PCA coefficients, k <= K (the first k components are used)
    rot   : (3,) axis-angle, trans: (3,), scale: float, alpha: (16,)

    Returns (V, 3).
    """
    v = np.asarray(md["v_template"], dtype=np.float64).copy()
    if beta is not None and np.size(beta):
        S = np.asarray(md["shapedirs"])[:, :, :len(beta)]
        v = v + S @ np.asarray(beta)  # (V,3,k) @ (k,) -> (V,3)
    if alpha is not None and np.size(alpha):
        v = v + np.asarray(md["partdirs"]) @ np.asarray(alpha)
    if rot is not None:
        R = rodrigues(torch.as_tensor(np.asarray(rot, dtype=np.float64))).numpy()
        v = v @ R.T
    v = scale * v
    if trans is not None:
        v = v + np.asarray(trans)
    return v
