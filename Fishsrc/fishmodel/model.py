"""
Fish shape model (the shape part of SMAL, plus an explicit similarity transform):

    v_shaped = v_template + B_S beta  [+ B_part alpha]
    M        = s * R(rot) v_shaped + trans

beta  : PCA shape coefficients (SMAL's betas, ~ N(0,1))
alpha : optional analytic part-scaling coefficients (template.build_partdirs)
rot   : axis-angle global rotation (3,), about the template origin
s     : global scale (fish are scanned at arbitrary sizes, SMAL keeps size in beta)
There is no skeleton / pose yet; the template topology is that of BaselineFish so
its rig can be added later.
"""
import numpy as np
import torch

from ._smal import rodrigues


class FishShapeModel(torch.nn.Module):
    def __init__(self, md, n_betas=None, use_partdirs=False, dtype=torch.float64, device="cpu"):
        super().__init__()
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)
        V = len(md["v_template"])
        S = md.get("shapedirs")
        S = np.zeros((V, 3, 0)) if S is None else np.asarray(S)
        if n_betas is not None:
            S = S[:, :, :n_betas]
        P = np.asarray(md["partdirs"]) if use_partdirs else np.zeros((V, 3, 0))
        self.register_buffer("v_template", T(md["v_template"]))
        self.register_buffer("shapedirs", T(S))
        self.register_buffer("partdirs", T(P))
        self.n_betas, self.n_parts = S.shape[2], P.shape[2]
        self.faces = np.asarray(md["f"])

    def shape(self, beta=None, alpha=None):
        """Rest shape (N, V, 3) in the canonical (template) frame and size."""
        v = self.v_template[None]
        if beta is not None and self.n_betas:
            v = v + torch.einsum("vck,nk->nvc", self.shapedirs, beta[:, :self.n_betas])
        if alpha is not None and self.n_parts:
            v = v + torch.einsum("vck,nk->nvc", self.partdirs, alpha)
        return v

    def forward(self, beta=None, rot=None, trans=None, scale=None, alpha=None):
        """All arguments batched: beta (N,nb), rot (N,3), trans (N,3), scale (N,), alpha (N,np)."""
        v = self.shape(beta, alpha)
        if rot is not None:
            v = v @ rodrigues(rot).transpose(-1, -2)
        if scale is not None:
            v = v * scale[:, None, None]
        if trans is not None:
            v = v + trans[:, None, :]
        return v


def model_vertices_np(md, beta=None, rot=None, trans=None, scale=1.0, alpha=None):
    """Numpy convenience wrapper (single fish)."""
    v = np.asarray(md["v_template"], dtype=np.float64).copy()
    if beta is not None and np.size(beta):
        S = np.asarray(md["shapedirs"])[:, :, :len(beta)]
        v = v + S @ np.asarray(beta)
    if alpha is not None and np.size(alpha):
        v = v + np.asarray(md["partdirs"]) @ np.asarray(alpha)
    if rot is not None:
        R = rodrigues(torch.as_tensor(np.asarray(rot, dtype=np.float64))).numpy()
        v = v @ R.T
    v = scale * v
    if trans is not None:
        v = v + np.asarray(trans)
    return v
