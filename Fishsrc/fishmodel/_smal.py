"""
Re-use of the generic building blocks of the SMAL parameter-recovery code
(SMAL/smal_online_V1.0/smal_fit). They are imported, not copied, so there is a
single implementation of each of them. What every imported name does:

From smal_fit/optim.py
    levenberg_marquardt(residual_fn, x0, n_iter, mask, project)
        Non-linear least squares  min_x 1/2 ||r(x)||^2.
        Jacobian J = dr/dx by forward-mode autodiff (torch.func.jacfwd: one forward
        pass per *free* unknown, cheap because we have few unknowns and many
        residuals). Each iteration solves the damped normal equations
            (J^T J + lambda * diag(J^T J)) dx = -J^T r
        and accepts the step if the cost decreases (lambda /= 3) or rejects it and
        increases the damping (lambda *= 4). `mask` freezes unknowns (their
        Jacobian columns are not even computed); `project` maps an accepted x back
        to a canonical chart (we use it to wrap the rotation vector to |r| <= pi).

From smal_fit/fit_nocorr.py
    sample_surface(V, F, n, seed) -> (P, N, face_index)
        n random points uniformly distributed over the *area* of a triangle mesh:
        a face is chosen with probability area/total_area, then a uniform point
        inside it  P = a + u (b - a) + v (c - a)  with (u, v) folded so u + v <= 1.
        N is the unit face normal of the chosen face.
    closest_point_on_triangles(p, a, b, c)
        Exact closest point to p on triangle (a, b, c), vectorised (Ericson,
        Real-Time Collision Detection 5.1.5): decides whether the closest point is
        a vertex, lies on an edge or inside the face, via barycentric tests.
    compatible_nn(tree, Q, NQ, NP, k=8, cos_min=0.3) -> (index, valid)
        For every query point Q_i: among its k nearest points in `tree`, the
        first whose normal agrees with NQ_i (dot product > cos_min). Prevents
        matching e.g. the left side of a thin fin to its right side.
    gm_weights(r, sigma) = sigma^4 / (sigma^2 + r^2)^2
        IRLS weights of the Geman-McClure robust cost
        rho(r) = sigma^2 r^2 / (sigma^2 + r^2): ~1 for r << sigma, ~(sigma/r)^4
        (i.e. ignored) for r >> sigma.
    signed_axis_rotations() -> list of 24 matrices
        All proper rotations (det = +1) that permute and/or flip the coordinate
        axes; used to enumerate the possible matchings of two PCA frames.
    umeyama(A, B) -> (R, t, s)
        Closed-form similarity minimising sum ||s R A_i + t - B_i||^2
        (Umeyama 1991): SVD of the cross-covariance, reflection-corrected.
    pca_frame(P) -> (centroid, E)
        Centroid and principal axes of a point set; E[:, 0] is the major axis,
        E[:, 2] the minor one; det(E) = +1 (right-handed).

From smal_fit/fit_corr.py
    kabsch(A, B, w=None) -> (R, t)
        Weighted best rotation + translation with R A_i + t ~ B_i (no scale).

From smal_fit/smal_torch.py
    rodrigues(r)
        Axis-angle (...,3) -> rotation matrix (...,3,3):
        R = I + a K + b K^2,  K = [r]_x,  a = sin(t)/t,  b = (1 - cos t)/t^2,
        t = |r|; Taylor series near t = 0 so that value and gradient stay exact.
    vertex_normals(v, f)
        Area-weighted vertex normals (sum of the un-normalised face normals of the
        adjacent triangles, then normalised). Works on numpy or torch input.

From smal_fit/smal_io.py
    read_ply(path) -> (V, F)      triangle PLY reader (ascii / binary LE)
    write_ply(path, v, f)         binary little-endian triangle PLY writer
"""
import os
import sys

# .../ARK/SMAL/smal_online_V1.0, the folder that contains the `smal_fit` package
SMAL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "SMAL", "smal_online_V1.0"))
if SMAL_DIR not in sys.path:
    sys.path.insert(0, SMAL_DIR)

from smal_fit.fit_corr import kabsch  # noqa: E402,F401
from smal_fit.fit_nocorr import (  # noqa: E402,F401
    closest_point_on_triangles,
    compatible_nn,
    gm_weights,
    pca_frame,
    sample_surface,
    signed_axis_rotations,
    umeyama,
)
from smal_fit.optim import levenberg_marquardt  # noqa: E402,F401
from smal_fit.smal_io import read_ply, write_ply  # noqa: E402,F401
from smal_fit.smal_torch import rodrigues, vertex_normals  # noqa: E402,F401
