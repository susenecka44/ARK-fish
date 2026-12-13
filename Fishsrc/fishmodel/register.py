"""
Registration of the fish template to a scan, using the scan *surface only*
(no vertex correspondences, no landmarks). Same matching machinery as the SMAL
surface fitter (smal_fit/fit_nocorr.py): exact closest points on the scan
triangles, normal-compatible nearest neighbours, Geman-McClure IRLS.

Notation used throughout
------------------------
    v_t        template vertices (V, 3)            B      shape basis (V, 3, nb)
    alpha      basis coefficients (nb,)            R, t, s  rotation, translation, scale
    M(x)       model vertices = s R (v_t + B alpha) + t      (in the scan frame)
    S, N_S     scan surface samples and their normals (20000)
    L          scan length (extent along its major principal axis); every distance
               is divided by L, so all thresholds are relative and size-independent
    sigma      robust scale of the Geman-McClure weights (relative to L)

Stages
------
  S0  similarity: 24 PCA-axis hypotheses, each refined by trimmed similarity ICP
      (closed-form Umeyama) on the template body (fins excluded); best distinct kept.
  S1  coarse shape: model-based ICP + Levenberg-Marquardt on
        x = [alpha (basis coefficients), rotation (axis-angle), translation, log scale]
      with   M(x) = s R (v_template + B alpha) + t.
      B = partdirs (analytic part scaling) when building the model, or shapedirs
      (PCA) when fitting a finished model.
  S2  non-rigid: ARAP-regularised ICP on the free vertex positions Y. With matches
      fixed and the local rotations fixed, the energy is quadratic in Y, so each round
      is one sparse linear solve (local/global alternation, Sorkine & Alexa 2007).
The canonical (unposed, unscaled) shape is  R^T (Y - t) / s.
"""
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ._smal import (closest_point_on_triangles, compatible_nn, gm_weights, levenberg_marquardt,
                    pca_frame, rodrigues, sample_surface, signed_axis_rotations, umeyama,
                    vertex_normals)
from .template import REGIONS

DT = torch.float64  # all optimisation in double precision (as in the SMAL fitter)


def major_extent(P):
    """Length of a point set along its major principal axis:
        q_i = (P_i - centroid) . e_1,   extent = max q - min q
    Used as "the fish length" (the unit of every relative quantity)."""
    c, E = pca_frame(P)
    q = (P - c) @ E[:, 0]
    return float(q.max() - q.min())


def fixed_surface_samples(V, F, n, seed=0):
    """Area-uniform samples stored as (face index, barycentric weights) so that they
    can be re-evaluated on any deformation of the mesh:

        P_k = bary_k0 V[F[fi_k, 0]] + bary_k1 V[F[fi_k, 1]] + bary_k2 V[F[fi_k, 2]]

    Sampling: face chosen with probability area / total area; (u, v) uniform in the
    unit square, folded into the triangle (u + v > 1  ->  1 - u, 1 - v), barycentric
    weights (1 - u - v, u, v).

    Why: the template's vertex density is very uneven (the head with eyes, mouth and
    gills holds ~65 % of the vertices); anything computed per vertex would mostly
    "see" the head. Rankings and the S0 alignment therefore use these samples.

    Returns (fi (n,), bary (n, 3)).
    """
    rng = np.random.default_rng(seed)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    fi = rng.choice(len(F), size=n, p=a / a.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return fi, np.stack([1 - u - v, u, v], 1)


class FishRegistration:
    """Surface-only registration of a fish template to one scan.

    Usage:  fit = FishRegistration(md, V_scan, F_scan).run()

    Parameters
    ----------
    md        : model dict (fish_template.pkl, or fish_model.pkl)
    V, F      : scan vertices (n, 3) and triangles (m, 3), any size / orientation
    basis     : "partdirs" (16 analytic directions, used while building the model) or
                "shapedirs" (PCA betas, used to fit a finished model)
    n_basis   : use only the first n_basis directions (None = all)
    n_samples : number of scan surface samples S
    seed      : random seed of all samplings (results are deterministic)
    verbose   : print progress
    """

    # S1 stages: (name, basis columns to free, n_outer, sigma, w_alpha, cos_min, p2point, lm_iter)
    #   group    : which basis columns are free ("none" / "body" / "all"); rotation,
    #              translation and scale are always free
    #   n_outer  : ICP rounds (re-match, then lm_iter Levenberg-Marquardt steps)
    #   sigma    : Geman-McClure scale (relative to L): residuals >> sigma are ignored
    #   w_alpha  : weight of the prior ||alpha||^2 (keeps the coefficients small)
    #   cos_min  : minimum normal agreement n_model . n_scan for a valid match
    #   p2point  : weight of the point-to-point term relative to point-to-plane
    # Annealing: coarse to fine. Large sigma / strong prior / much point-to-point first
    # (robust, does not slide), then the details are trusted more and more.
    S1_STAGES = [
        ("S1a similarity", "none", 6, 0.2, 1e-2, 0.3, 0.5, 3),
        ("S1b + body proportions", "body", 8, 0.1, 1e-3, 0.3, 0.3, 3),
        ("S1c + all", "all", 8, 0.05, 3e-4, 0.4, 0.2, 3),
        ("S1d refine", "all", 6, 0.03, 1e-4, 0.5, 0.1, 3),
    ]
    # S2 levels: (lambda_arap, n_outer, sigma, cos_min, p2point)
    #   lambda_arap: weight of the as-rigid-as-possible term; stiff first (large-scale
    #   fit), then softer (details). Each level runs n_outer local/global rounds.
    S2_LEVELS = [
        (10.0, 6, 0.05, 0.4, 0.3),
        (3.0, 6, 0.03, 0.5, 0.2),
        (1.0, 6, 0.02, 0.5, 0.1),
        (0.3, 6, 0.01, 0.5, 0.1),
    ]

    def __init__(self, md, V, F, basis="partdirs", n_basis=None, n_samples=20000, seed=0,
                 verbose=True):
        self.verbose = verbose
        self.md = md
        # ---- template side
        self.vt = np.asarray(md["v_template"], dtype=np.float64)
        self.f = np.asarray(md["f"])
        B = np.asarray(md.get(basis, np.zeros((len(self.vt), 3, 0))), dtype=np.float64)
        if n_basis is not None:
            B = B[:, :, :n_basis]
        self.B = B
        self.nb = B.shape[2]  # number of shape coefficients (16 for partdirs)
        self.basis = basis
        names = md.get("part_names", []) if basis == "partdirs" else [f"beta{k}" for k in range(self.nb)]
        # column groups released stage by stage ("body" = everything except fin sizes)
        self.groups = {"none": [], "all": list(range(self.nb)),
                       "body": [k for k, n in enumerate(names) if not n.startswith("size_")]}
        self.labels = np.asarray(md["region_labels"])
        self.fin = np.asarray(md["fin_mask"])  # fins + caudal fin
        self.edges = np.asarray(md["edges"])
        a = np.asarray(md["vertex_area"], dtype=np.float64)
        self.varea = a / a.mean()  # area weights: data term is uniform over the *surface*
        # ---- the scan: only its surface is used
        V = np.asarray(V, dtype=np.float64)
        F = np.asarray(F)
        tri = V[F]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # un-normalised face normals
        keep = np.linalg.norm(fn, axis=1) > 0  # drop zero-area triangles (no normal)
        self.TV, self.TF = V, F[keep]
        self.TFN = fn[keep] / np.linalg.norm(fn[keep], axis=1, keepdims=True)  # unit face normals
        # area-uniform samples S with normals NS; S_face = scan triangle each sample lies on
        self.S, self.NS, self.S_face = sample_surface(self.TV, self.TF, n_samples, seed)
        self.tree_S = cKDTree(self.S)
        self.center, self.frame = pca_frame(self.S)  # scan centroid and principal axes
        self.length = major_extent(self.S)  # unit of all relative quantities
        self.log = []
        # fixed area-uniform samples on the template (whole surface / body without fins):
        # the template's vertex density is very uneven (the head with eyes and mouth holds
        # ~65 % of the vertices), so rankings and the S0 alignment use surface samples.
        self.samp_fi, self.samp_bary = fixed_surface_samples(self.vt, self.f, 15000, seed)
        body_faces = np.where((~self.fin[self.f]).all(1))[0]  # faces with 3 non-fin corners
        fi, self.body_bary = fixed_surface_samples(self.vt, self.f[body_faces], 8000, seed + 1)
        self.body_fi = body_faces[fi]
        # torch constants
        self.vt_t = torch.as_tensor(self.vt, dtype=DT)
        self.B_t = torch.as_tensor(B, dtype=DT)

    # ------------------------------------------------------------------ helpers
    def say(self, *a):
        """print() only when verbose."""
        if self.verbose:
            print(*a, flush=True)

    def unpack(self, x):
        """Split the parameter vector  x = [alpha (nb) | rot (3) | t (3) | log s (1)]."""
        nb = self.nb
        return x[:nb], x[nb:nb + 3], x[nb + 3:nb + 6], x[nb + 6]

    def pack(self, alpha, rot, trans, logs):
        """Inverse of unpack: build the torch parameter vector from numpy pieces.
        The scale is stored as log s: it can never become negative and LM steps are
        relative (a step of 0.1 = about 10 % bigger)."""
        T = lambda a: torch.as_tensor(np.atleast_1d(np.asarray(a, dtype=np.float64)), dtype=DT)
        return torch.cat([T(alpha).reshape(-1), T(rot), T(trans), T(logs)])

    def project(self, x):
        """Canonical chart of the rotation vector, applied after every accepted LM step:
        if |r| > pi, replace r by the equivalent shorter vector  r (1 - 2 pi / |r|)
        (rotation by |r| about axis a == rotation by |r| - 2 pi about a)."""
        nb = self.nb
        r = x[nb:nb + 3]
        n = r.norm()
        if n > np.pi:
            r = r * (1 - 2 * np.pi / n)
        return torch.cat([x[:nb], r, x[nb + 3:]])

    def verts(self, x):
        """Model vertices (torch, differentiable):  M = exp(log s) (v_t + B alpha) R^T + t."""
        a, r, t, ls = self.unpack(x)
        v = self.vt_t + (self.B_t @ a if self.nb else 0.0)  # (V,3,nb) @ (nb,) -> (V,3)
        return torch.exp(ls) * v @ rodrigues(r).T + t

    def verts_np(self, x):
        """verts() as a numpy array (no gradient)."""
        return self.verts(x).detach().numpy()

    def similarity(self, x):
        """(R (3,3), t (3,), s, alpha) as numpy values."""
        a, r, t, ls = (z.detach().numpy() for z in self.unpack(x))
        return Rotation.from_rotvec(r).as_matrix(), t, float(np.exp(ls)), a

    def surface_points(self, M, fi=None, bary=None):
        """Re-evaluate fixed template surface samples on the deformed vertices M:
            P_k = sum_j bary[k, j] * M[f[fi[k], j]]
        (default: the 15000 whole-surface samples)."""
        fi = self.samp_fi if fi is None else fi
        bary = self.samp_bary if bary is None else bary
        return np.einsum("nk,nkc->nc", bary, M[self.f[fi]])

    def chamfer(self, M):
        """Symmetric Chamfer distance (relative to the fish length) between area-uniform
        samples of the model (P) and of the scan (S):

            chamfer = 1/2 ( mean_p min_s |p - s| + mean_s min_p |s - p| ) / L

        Used to rank alternative solutions (hypotheses) and for progress output."""
        P = self.surface_points(M)
        d1, _ = self.tree_S.query(P)
        d2, _ = cKDTree(P).query(self.S)
        return 0.5 * (d1.mean() + d2.mean()) / self.length

    def closest_on_scan(self, M, NM=None, cos_min=0.3, k=8):
        """Exact closest point on the scan surface for every point of M.

        The scan has up to 600k triangles, so testing all of them is impossible:
          1. find the k nearest scan samples of each point (KD-tree);
          2. their source triangles are the candidates;
          3. compute the exact closest point on each candidate triangle
             (closest_point_on_triangles) and its distance;
          4. if model normals NM are given, reject candidates whose triangle normal
             disagrees:  n_tri . n_model <= cos_min  (keeps e.g. the two sides of a
             thin fin apart);
          5. keep the nearest valid candidate.

        Returns
        -------
        C     (n, 3) closest points
        N     (n, 3) unit normal of the triangle C lies on
        valid (n,)   False if no candidate passed the normal test
        """
        _, nn = self.tree_S.query(M, k=k)  # (n, k) indices of the nearest samples
        faces = self.S_face[nn]  # (n, k) candidate triangles
        tri = self.TV[self.TF[faces]]  # (n, k, 3 corners, 3)
        C = closest_point_on_triangles(M[:, None], tri[:, :, 0], tri[:, :, 1], tri[:, :, 2])
        d = np.linalg.norm(C - M[:, None], axis=-1)  # (n, k)
        if NM is not None:
            ok = np.einsum("nkc,nc->nk", self.TFN[faces], NM) > cos_min
            d = np.where(ok, d, np.inf)
        j = d.argmin(1)
        r = np.arange(len(M))
        return C[r, j], self.TFN[faces[r, j]], np.isfinite(d[r, j])

    def matches(self, M, sigma, cos_min):
        """Correspondences in both directions with robust (Geman-McClure) weights.

        model -> scan (every model vertex i):
            T_i   = exact closest compatible scan point, NT_i its triangle normal
            r_i   = |M_i - T_i| / L
            w_ms  = GM(r_i, sigma) * valid_i * area_i        (area_i: mean 1)
        scan -> model (every scan sample k):
            j_k   = nearest model vertex with a compatible normal (compatible_nn)
            r_k   = n_M[j_k] . (M[j_k] - S_k) / L            (point-to-plane)
            w_sm  = GM(r_k, sigma) * valid_k
        GM(r, sigma) = sigma^4 / (sigma^2 + r^2)^2.

        Both directions are needed: model -> scan alone would leave parts of the scan
        unexplained (e.g. a fin the template does not reach); scan -> model pulls the
        template into them.

        Returns (NM, T, NT, w_ms, i_sm, w_sm), NM = model vertex normals.
        """
        NM = vertex_normals(M, self.f)
        T, NT, ok_ms = self.closest_on_scan(M, NM, cos_min)
        r_ms = np.linalg.norm(M - T, axis=1) / self.length
        w_ms = gm_weights(r_ms, sigma) * ok_ms * self.varea
        i_sm, ok_sm = compatible_nn(cKDTree(M), self.S, self.NS, NM, cos_min=cos_min)
        r_sm = np.einsum("ic,ic->i", NM[i_sm], M[i_sm] - self.S) / self.length
        w_sm = gm_weights(r_sm, sigma) * ok_sm
        return NM, T, NT, w_ms, i_sm, w_sm

    # ------------------------------------------------------------ S0 similarity
    def similarity_icp(self, R, t, s, vt, nt, n_iter=30, keep=0.8):
        """Closed-form *trimmed* similarity ICP (as SurfaceFitter.similarity_icp in fit_nocorr).

        Each iteration, for the template points A = s vt R^T + t (normals nt R^T):
          1. match A -> scan and scan -> A with normal-compatible nearest neighbours;
             the first third of the iterations ignores normals (cos_min = -1),
             because under a wrong initial rotation every normal is wrong;
          2. trimming: keep only the best `keep` (80 %) of the matches in each
             direction, so that parts that genuinely differ (fins, a bent tail)
             do not drag the whole body;
          3. solve  min_{R,t,s} sum |s R a_i + t - b_i|^2  in closed form (Umeyama).

        Score: trimmed Chamfer (mean of the best 80 % distances, both directions) / L.

        Returns (R, t, s, score).
        """
        for it in range(n_iter):
            A = s * vt @ R.T + t
            NA = nt @ R.T
            cos_min = -1.0 if it < n_iter // 3 else 0.3
            i1, ok1 = compatible_nn(self.tree_S, A, NA, self.NS, cos_min=cos_min)  # template -> scan
            i2, ok2 = compatible_nn(cKDTree(A), self.S, self.NS, NA, cos_min=cos_min)  # scan -> template
            d1 = np.where(ok1, np.linalg.norm(A - self.S[i1], axis=1), np.inf)
            d2 = np.where(ok2, np.linalg.norm(A[i2] - self.S, axis=1), np.inf)
            # trimming: drop matches beyond the `keep` quantile of the valid distances
            ok1 &= d1 <= np.quantile(d1[ok1], keep) if ok1.any() else ok1
            ok2 &= d2 <= np.quantile(d2[ok2], keep) if ok2.any() else ok2
            # all kept pairs (template point, scan point) from both directions -> Umeyama
            R, t, s = umeyama(np.concatenate([vt[ok1], vt[i2[ok2]]]),
                              np.concatenate([self.S[i1[ok1]], self.S[ok2]]))
        A = s * vt @ R.T + t
        d1, _ = self.tree_S.query(A)
        d2, _ = cKDTree(A).query(self.S)
        ch = 0.5 * (np.sort(d1)[:int(keep * len(d1))].mean()
                    + np.sort(d2)[:int(keep * len(d2))].mean()) / self.length
        return R, t, s, ch

    def hypotheses(self):
        """S0: candidate similarity alignments of the template onto the scan.

        A fish's principal axes are ordered length > height > width, but the SIGN of
        each axis is ambiguous (head/tail, back/belly), and the order can change for
        unusual bodies. We therefore try all 24 axis matchings:
            R_h = E_scan Q_h E_template^T          (Q_h: signed_axis_rotations)
            s0  = L_scan / L_template               (major extents)
            t_h = c_scan - s0 R_h c_template        (centroids on top of each other)
        refine each with similarity_icp on 8000 area-uniform BODY samples (fins and
        tail fin excluded: their pose and shape vary most between fish), sort by the
        trimmed Chamfer score and keep only hypotheses that differ by > 20 degrees
        from every better one (many starts converge to the same alignment).

        Returns list of (score, hypothesis index, R, t, s), best first.
        """
        tri = self.vt[self.f[self.body_fi]]
        vt = np.einsum("nk,nkc->nc", self.body_bary, tri)  # area-uniform body samples
        nt = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nt /= np.linalg.norm(nt, axis=1, keepdims=True).clip(1e-12)
        cm, Em = pca_frame(vt)
        s0 = self.length / major_extent(self.vt)
        hyps = []
        for h, Q in enumerate(signed_axis_rotations()):
            R = self.frame @ Q @ Em.T
            t = self.center - s0 * R @ cm
            R, t, s, ch = self.similarity_icp(R, t, s0, vt, nt)
            hyps.append((ch, h, R, t, s))
        hyps.sort(key=lambda z: z[0])
        distinct = []
        for hy in hyps:
            # angle of the relative rotation R_hy^T R_d between two hypotheses
            if all(np.degrees(Rotation.from_matrix(hy[2].T @ d[2]).magnitude()) > 20 for d in distinct):
                distinct.append(hy)
        return distinct

    def x_from_similarity(self, R, t, s):
        """Parameter vector for a pure similarity (alpha = 0)."""
        return self.pack(np.zeros(self.nb), Rotation.from_matrix(R).as_rotvec(), t, np.log(s))

    # --------------------------------------------------------------- S1 coarse
    def mask(self, cols):
        """Boolean mask of the free unknowns for levenberg_marquardt: the selected basis
        columns plus, always, rotation (3), translation (3) and log scale (1)."""
        m = torch.zeros(self.nb + 7, dtype=torch.bool)
        m[list(cols)] = True
        m[self.nb:] = True
        return m

    def coarse(self, x, stages, tag=""):
        """S1: model-based ICP + Levenberg-Marquardt on x = [alpha, rot, t, log s].

        For every stage, `n_outer` times:
          1. compute the matches on the current model (numpy) and FREEZE them;
          2. minimise, with a few LM steps, 1/2 ||r(x)||^2 where
                 d_i = (M_i(x) - T_i) / L          (model -> scan, i over model vertices)
                 e_k = (M_jk(x) - S_k) / L         (scan -> model, k over scan samples)
                 r(x) = [ sqrt(w_ms_i / V)          * (d_i . NT_i)       point-to-plane
                          sqrt(p2p) sqrt(w_ms_i/V)  * d_i                point-to-point (3 per vertex)
                          sqrt(w_sm_k / N_S)        * (e_k . NM_jk)      point-to-plane (model normal)
                          sqrt(p2p) sqrt(w_sm_k/N_S)* e_k                point-to-point
                          sqrt(w_alpha)             * alpha ]            prior
             i.e. the cost is a weighted MEAN of squared relative distances plus
             w_alpha ||alpha||^2, so the weights mean the same thing for any number
             of points and any fish size.
             Point-to-plane lets the surface slide along the scan (fast convergence
             on smooth surfaces); the point-to-point part stops it from sliding too
             far and is reduced stage by stage.

        Parameters
        ----------
        x      : torch parameter vector (start)
        stages : list of S1_STAGES entries
        tag    : prefix of the progress output

        Returns the optimised x.
        """
        L = self.length
        tt = lambda a: torch.as_tensor(a, dtype=DT)
        for name, group, n_outer, sigma, w_alpha, cos_min, p2p, lm_iter in stages:
            m = self.mask(self.groups[group])
            for it in range(n_outer):
                # (1) correspondences for the current x, frozen during the LM steps
                M = self.verts_np(x)
                NM, T, NT, w_ms, i_sm, w_sm = self.matches(M, sigma, cos_min)
                T_t, NT_t = tt(T), tt(NT)
                sw_ms = tt(np.sqrt(w_ms / len(M)))  # sqrt of the per-vertex weight (mean over V)
                S_t, NMs_t = tt(self.S), tt(NM[i_sm])
                sw_sm = tt(np.sqrt(w_sm / len(self.S)))  # sqrt of the per-sample weight (mean over N_S)
                idx = torch.as_tensor(i_sm)
                a_pt, sa = p2p ** 0.5, w_alpha ** 0.5

                def residual(xx):
                    """Residual vector r(x) of the docstring above (matches frozen)."""
                    Mv = self.verts(xx)
                    d = (Mv - T_t) / L
                    e = (Mv[idx] - S_t) / L
                    a = xx[:self.nb]
                    return torch.cat([sw_ms * (d * NT_t).sum(1), ((a_pt * sw_ms)[:, None] * d).reshape(-1),
                                      sw_sm * (e * NMs_t).sum(1), ((a_pt * sw_sm)[:, None] * e).reshape(-1),
                                      sa * a])

                # (2) a few damped Gauss-Newton steps on the free unknowns
                x, cost = levenberg_marquardt(residual, x, n_iter=lm_iter, mask=m, project=self.project)
                self.log.append((f"{tag} {name}", it, cost))
            self.say(f"   [{tag} {name}] cost {cost:.3e}  chamfer {self.chamfer(self.verts_np(x)):.2e}")
        return x

    # ------------------------------------------------------------ S2 non-rigid
    def arap_rotations(self, P, Y):
        """ARAP local step: per vertex, the rotation that best maps the edges of the
        reference shape P onto the edges of the current shape Y.

            S_i = sum_{j in N(i)} (p_i - p_j)(y_i - y_j)^T          (3x3 covariance)
            R_i = argmin_R sum_j |(y_i - y_j) - R (p_i - p_j)|^2  =  argmax_R tr(R S_i)
                = V U^T    with  S_i = U Sigma V^T  (SVD)
            if det(R_i) < 0 (reflection): negate the last column of V
            (the one of the smallest singular value) and recompute.

        Each undirected edge (i, j) contributes the same outer product to both end
        points ((p_j - p_i)(y_j - y_i)^T = (p_i - p_j)(y_i - y_j)^T).
        All V SVDs run as one batched call.

        Returns (V, 3, 3) rotations.
        """
        E = self.edges
        ep = P[E[:, 0]] - P[E[:, 1]]
        ey = Y[E[:, 0]] - Y[E[:, 1]]
        C = np.einsum("ea,eb->eab", ep, ey)  # per-edge outer products
        S = np.zeros((len(P), 3, 3))
        np.add.at(S, E[:, 0], C)
        np.add.at(S, E[:, 1], C)
        U, _, Vt = np.linalg.svd(S)
        R = np.einsum("nba,ncb->nac", Vt, U)  # R = V U^T   (R[a,c] = sum_b Vt[b,a] U[c,b])
        flip = np.linalg.det(R) < 0
        if flip.any():
            Vt[flip, 2] *= -1
            R[flip] = np.einsum("nba,ncb->nac", Vt[flip], U[flip])
        return R

    def nonrigid(self, P, levels=None, tag=""):
        """S2: ARAP-regularised non-rigid ICP, starting from (and regularised towards)
        the coarse fit P (V, 3). The unknowns are all vertex positions Y (V x 3).

        Energy (matches, weights and rotations R_i fixed within a round):

            E(Y) = 1/(V L^2)   sum_i w_i [ (NT_i.(y_i - T_i))^2 + p2p |y_i - T_i|^2 ]      model->scan
                 + 1/(N_S L^2) sum_k w_k [ (NM_jk.(y_jk - S_k))^2 + p2p |y_jk - S_k|^2 ]   scan->model
                 + lambda/(|E| L^2) sum_(i,j) | (y_i - y_j) - 1/2 (R_i + R_j)(p_i - p_j) |^2  ARAP

        ARAP (as-rigid-as-possible): every small neighbourhood must look like the
        coarse shape P up to its OWN rotation R_i. Local rotations are free, stretch
        and shear are penalised. (A plain Laplacian on the displacements would also
        penalise rotations, i.e. fight a bent tail or a fin held at another angle.)
        The edge term uses the average of the two end-point rotations, which is what
        summing the standard one-sided ARAP terms of both end points gives.

        Each round (local/global alternation, Sorkine & Alexa 2007):
          1. re-match on the current Y (normals from Y);
          2. local step: R_i = arap_rotations(P, Y);
          3. global step: E is quadratic in Y, so its minimum solves the sparse
             linear system (unknowns ordered y = [x_0, y_0, z_0, x_1, ...]):

                ( c (D^T D kron I_3) + H ) y = c (D^T tgt) + b,      c = lambda / (|E| L^2)

             D     : (|E| x V) edge incidence matrix, +1 at i and -1 at j per edge,
                     so D Y = all edge vectors and D^T D = graph Laplacian
             tgt   : (|E| x 3) target edge vectors 1/2 (R_i + R_j)(p_i - p_j)
             H     : block diagonal, one 3x3 block per vertex,
                     H_i = sum over its matches  w (n n^T + p2p I) / (count L^2)
                     (n n^T = point-to-plane part, couples x, y, z of the vertex)
             b_i   = sum over its matches  w (n n^T + p2p I) target / (count L^2)
             solved directly with scipy's sparse LU (spsolve), well under a second.

        Parameters
        ----------
        P      : (V, 3) coarse fit (scan frame), also the ARAP reference shape
        levels : list of (lambda, n_outer, sigma, cos_min, p2p); default S2_LEVELS

        Returns Y (V, 3), the registered vertices in the scan frame.
        """
        levels = self.S2_LEVELS if levels is None else levels
        n = len(P)
        E = self.edges
        # incidence matrix D: row e has +1 at column E[e,0] and -1 at column E[e,1]
        D = sp.coo_matrix((np.r_[np.ones(len(E)), -np.ones(len(E))],
                           (np.r_[np.arange(len(E)), np.arange(len(E))], np.r_[E[:, 0], E[:, 1]])),
                          shape=(len(E), n)).tocsr()
        Lap = sp.kron(D.T @ D, sp.eye(3)).tocsr()  # graph Laplacian acting on x, y, z
        ep = P[E[:, 0]] - P[E[:, 1]]  # reference edge vectors p_i - p_j
        L2 = self.length ** 2
        Y = P.copy()
        # row / column index of every entry of the per-vertex 3x3 blocks of H:
        # rows[i, a, b] = 3 i + a,  cols[i, a, b] = 3 i + b
        rows = (3 * np.arange(n)[:, None, None] + np.arange(3)[None, :, None]).repeat(3, 2)
        cols = (3 * np.arange(n)[:, None, None] + np.arange(3)[None, None, :]).repeat(3, 1)
        for lam, n_outer, sigma, cos_min, p2p in levels:
            for it in range(n_outer):
                # (1) matches on the current registration
                NM, T, NT, w_ms, i_sm, w_sm = self.matches(Y, sigma, cos_min)
                # (2) local step: best rotation of every 1-ring
                R = self.arap_rotations(P, Y)
                # ARAP target edge vectors  (R_i + R_j)/2 (p_i - p_j)
                tgt = 0.5 * np.einsum("eab,eb->ea", R[E[:, 0]] + R[E[:, 1]], ep)
                c_arap = lam / len(E) / L2
                # (3) data blocks: w (n n^T + p2p I) per vertex, both match directions
                I3 = np.eye(3)
                Hm = (w_ms / n / L2)[:, None, None] * (np.einsum("na,nb->nab", NT, NT) + p2p * I3)
                H = Hm.copy()
                b = np.einsum("nab,nb->na", Hm, T)  # H_i T_i
                ns = NM[i_sm]
                Hs = (w_sm / len(self.S) / L2)[:, None, None] * (np.einsum("na,nb->nab", ns, ns) + p2p * I3)
                np.add.at(H, i_sm, Hs)  # several scan samples may hit the same vertex
                np.add.at(b, i_sm, np.einsum("nab,nb->na", Hs, self.S))
                Hd = sp.coo_matrix((H.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * n, 3 * n))
                # tiny diagonal: keeps the matrix invertible even without any data
                A = (c_arap * Lap + Hd + 1e-12 * sp.eye(3 * n)).tocsc()
                rhs = c_arap * (D.T @ tgt).ravel() + b.ravel()
                # (4) global step: one sparse direct solve
                Y = spla.spsolve(A, rhs).reshape(n, 3)
            self.say(f"   [{tag} S2 lambda={lam:g}] chamfer {self.chamfer(Y):.2e}")
        return Y

    # --------------------------------------------------------------- metrics
    def evaluate(self, Y, n_samples=50000, seed=1):
        """Quality of a registration Y (all distances relative to the fish length L).

            d_ms : 50000 area-uniform samples on the registered surface -> exact
                   distance to the scan surface (no normal test). "Accuracy": is the
                   model where the scan is?
            d_sm : every scan sample -> distance to the nearest of those 50000 model
                   samples. "Completeness": is every part of the scan covered?
            dv   : every registered vertex -> exact distance to the scan surface
                   (per-vertex error map, and per-region means).

        Returns
        -------
        metrics dict:
            length, chamfer_rel = 1/2 (mean d_ms + mean d_sm),
            m2s_mean_rel, s2m_mean_rel, m2s_p95_rel, s2m_p95_rel (95th percentiles),
            model_within_1pct / scan_within_1pct (fraction with distance < 1 % of L),
            err_<region>_rel (mean dv per body region)
        dv : (V,) per-vertex relative error
        """
        L = self.length
        P, _, _ = sample_surface(Y, self.f, n_samples, seed)
        C, _, _ = self.closest_on_scan(P)
        d_ms = np.linalg.norm(P - C, axis=1) / L  # model surface -> scan surface (accuracy)
        d_sm, _ = cKDTree(P).query(self.S)
        d_sm = d_sm / L  # scan -> model surface (completeness)
        Cv, _, _ = self.closest_on_scan(Y)
        dv = np.linalg.norm(Y - Cv, axis=1) / L
        out = {"length": L, "chamfer_rel": 0.5 * (d_ms.mean() + d_sm.mean()),
               "m2s_mean_rel": d_ms.mean(), "s2m_mean_rel": d_sm.mean(),
               "m2s_p95_rel": np.quantile(d_ms, 0.95), "s2m_p95_rel": np.quantile(d_sm, 0.95),
               "model_within_1pct": (d_ms < 0.01).mean(), "scan_within_1pct": (d_sm < 0.01).mean()}
        for k, r in enumerate(REGIONS):
            sel = self.labels == k
            out[f"err_{r}_rel"] = dv[sel].mean() if sel.any() else np.nan
        return out, dv

    # ------------------------------------------------------------------- run
    def run(self, n_first=4, n_keep=2, nonrigid=True, tag=""):
        """Full registration (funnel over the S0 hypotheses).

          S0  -> distinct similarity hypotheses
          S1a for the `n_first` best hypotheses, ranked by surface Chamfer
          S1b..S1d for the `n_keep` best of those, ranked again
          S2  (if nonrigid) for the winner
        Carrying two candidates through all of S1 makes the choice robust when a wrong
        orientation looks good early (e.g. a bent fish that fits better upside down
        while the body proportions are still those of the template).

        Returns
        -------
        dict with
            alpha, R, rot (axis-angle), trans, scale   the S1 solution
            basis, hypothesis, candidates              which basis / start won
            coarse        (V,3) S1 vertices, scan frame
            coarse_rest   (V,3) S1 shape in the canonical frame: R^T (P - t) / s
            coarse_metrics      evaluate(coarse)
            registered    (V,3) S2 vertices, scan frame            (if nonrigid)
            registered_rest (V,3) R^T (Y - t) / s  -> input of the PCA (if nonrigid)
            metrics, vertex_error_rel                  evaluate(final result)
            time, log
        """
        t0 = time.time()
        hyps = self.hypotheses()
        self.say(f"  S0 best trimmed chamfers: {[f'{h[0]:.3f}(h{h[1]})' for h in hyps[:6]]}")
        cands = []
        for ch, h, R, t, s in hyps[:n_first]:
            x = self.coarse(self.x_from_similarity(R, t, s), self.S1_STAGES[:1], tag=f"{tag}h{h}")
            cands.append((self.chamfer(self.verts_np(x)), h, x))
        cands.sort(key=lambda z: z[0])
        cands2 = []
        for _, h, x in cands[:n_keep]:
            x = self.coarse(x, self.S1_STAGES[1:], tag=f"{tag}h{h}")
            cands2.append((self.chamfer(self.verts_np(x)), h, x))
        cands2.sort(key=lambda z: z[0])
        _, h, x = cands2[0]
        self.say(f"  S1 candidates (chamfer, hypothesis): {[(round(c[0], 4), c[1]) for c in cands2]}")
        P = self.verts_np(x)
        R, t, s, alpha = self.similarity(x)
        # canonical frame: undo the similarity row-wise, R^T (p - t) / s  ==  (p - t) @ R / s
        out = {"alpha": alpha, "R": R, "rot": Rotation.from_matrix(R).as_rotvec(), "trans": t,
               "scale": s, "basis": self.basis, "hypothesis": h,
               "candidates": [(c[0], c[1]) for c in cands2], "coarse": P,
               "coarse_rest": (P - t) @ R / s}
        out["coarse_metrics"], _ = self.evaluate(P)
        if nonrigid:
            Y = self.nonrigid(P, tag=f"{tag}h{h}")
            out["registered"] = Y
            out["registered_rest"] = (Y - t) @ R / s
            out["metrics"], out["vertex_error_rel"] = self.evaluate(Y)
        else:
            out["metrics"], out["vertex_error_rel"] = out["coarse_metrics"], None
        out["time"] = time.time() - t0
        out["log"] = self.log
        return out
