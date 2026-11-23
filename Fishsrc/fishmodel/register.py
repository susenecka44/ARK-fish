"""
Registration of the fish template to a scan, using the scan *surface only*
(no correspondences, no landmarks). Same matching machinery as the SMAL
surface fitter (smal_fit/fit_nocorr.py): exact closest points on the scan
triangles, normal-compatible nearest neighbours, Geman-McClure IRLS.

Stages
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

DT = torch.float64


def major_extent(P):
    c, E = pca_frame(P)
    q = (P - c) @ E[:, 0]
    return float(q.max() - q.min())


def fixed_surface_samples(V, F, n, seed=0):
    """Area-uniform samples as (face index, barycentric weights) so that they can be
    re-evaluated on any deformation of the mesh: P = sum_k bary_k V[F[fi, k]]."""
    rng = np.random.default_rng(seed)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    fi = rng.choice(len(F), size=n, p=a / a.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return fi, np.stack([1 - u - v, u, v], 1)


class FishRegistration:
    # S1 stages: (name, basis columns to free, n_outer, sigma, w_alpha, cos_min, p2point, lm_iter)
    # column groups are resolved in __init__ from the basis names.
    S1_STAGES = [
        ("S1a similarity", "none", 6, 0.2, 1e-2, 0.3, 0.5, 3),
        ("S1b + body proportions", "body", 8, 0.1, 1e-3, 0.3, 0.3, 3),
        ("S1c + all", "all", 8, 0.05, 3e-4, 0.4, 0.2, 3),
        ("S1d refine", "all", 6, 0.03, 1e-4, 0.5, 0.1, 3),
    ]
    # S2 levels: (lambda_arap, n_outer, sigma, cos_min, p2point)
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
        self.vt = np.asarray(md["v_template"], dtype=np.float64)
        self.f = np.asarray(md["f"])
        B = np.asarray(md.get(basis, np.zeros((len(self.vt), 3, 0))), dtype=np.float64)
        if n_basis is not None:
            B = B[:, :, :n_basis]
        self.B = B
        self.nb = B.shape[2]
        self.basis = basis
        names = md.get("part_names", []) if basis == "partdirs" else [f"beta{k}" for k in range(self.nb)]
        self.groups = {"none": [], "all": list(range(self.nb)),
                       "body": [k for k, n in enumerate(names) if not n.startswith("size_")]}
        self.labels = np.asarray(md["region_labels"])
        self.fin = np.asarray(md["fin_mask"])
        self.edges = np.asarray(md["edges"])
        a = np.asarray(md["vertex_area"], dtype=np.float64)
        self.varea = a / a.mean()  # area weights: data term is uniform over the *surface*
        # ---- the scan: only its surface is used
        V = np.asarray(V, dtype=np.float64)
        F = np.asarray(F)
        tri = V[F]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        keep = np.linalg.norm(fn, axis=1) > 0
        self.TV, self.TF = V, F[keep]
        self.TFN = fn[keep] / np.linalg.norm(fn[keep], axis=1, keepdims=True)
        self.S, self.NS, self.S_face = sample_surface(self.TV, self.TF, n_samples, seed)
        self.tree_S = cKDTree(self.S)
        self.center, self.frame = pca_frame(self.S)
        self.length = major_extent(self.S)  # unit of all relative quantities
        self.log = []
        # fixed area-uniform samples on the template (whole surface / body without fins):
        # the template's vertex density is very uneven (the head with eyes and mouth holds
        # ~65 % of the vertices), so rankings and the S0 alignment use surface samples.
        self.samp_fi, self.samp_bary = fixed_surface_samples(self.vt, self.f, 15000, seed)
        body_faces = np.where((~self.fin[self.f]).all(1))[0]
        fi, self.body_bary = fixed_surface_samples(self.vt, self.f[body_faces], 8000, seed + 1)
        self.body_fi = body_faces[fi]
        # torch constants
        self.vt_t = torch.as_tensor(self.vt, dtype=DT)
        self.B_t = torch.as_tensor(B, dtype=DT)

    # ------------------------------------------------------------------ helpers
    def say(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def unpack(self, x):
        nb = self.nb
        return x[:nb], x[nb:nb + 3], x[nb + 3:nb + 6], x[nb + 6]

    def pack(self, alpha, rot, trans, logs):
        T = lambda a: torch.as_tensor(np.atleast_1d(np.asarray(a, dtype=np.float64)), dtype=DT)
        return torch.cat([T(alpha).reshape(-1), T(rot), T(trans), T(logs)])

    def project(self, x):
        nb = self.nb
        r = x[nb:nb + 3]
        n = r.norm()
        if n > np.pi:
            r = r * (1 - 2 * np.pi / n)
        return torch.cat([x[:nb], r, x[nb + 3:]])

    def verts(self, x):
        a, r, t, ls = self.unpack(x)
        v = self.vt_t + (self.B_t @ a if self.nb else 0.0)
        return torch.exp(ls) * v @ rodrigues(r).T + t

    def verts_np(self, x):
        return self.verts(x).detach().numpy()

    def similarity(self, x):
        a, r, t, ls = (z.detach().numpy() for z in self.unpack(x))
        return Rotation.from_rotvec(r).as_matrix(), t, float(np.exp(ls)), a

    def surface_points(self, M, fi=None, bary=None):
        fi = self.samp_fi if fi is None else fi
        bary = self.samp_bary if bary is None else bary
        return np.einsum("nk,nkc->nc", bary, M[self.f[fi]])

    def chamfer(self, M):
        """Symmetric Chamfer (relative to the fish length) between area-uniform samples."""
        P = self.surface_points(M)
        d1, _ = self.tree_S.query(P)
        d2, _ = cKDTree(P).query(self.S)
        return 0.5 * (d1.mean() + d2.mean()) / self.length

    def closest_on_scan(self, M, NM=None, cos_min=0.3, k=8):
        """Exact closest point on the scan for every point of M (normal-compatible if NM given)."""
        _, nn = self.tree_S.query(M, k=k)
        faces = self.S_face[nn]
        tri = self.TV[self.TF[faces]]
        C = closest_point_on_triangles(M[:, None], tri[:, :, 0], tri[:, :, 1], tri[:, :, 2])
        d = np.linalg.norm(C - M[:, None], axis=-1)
        if NM is not None:
            ok = np.einsum("nkc,nc->nk", self.TFN[faces], NM) > cos_min
            d = np.where(ok, d, np.inf)
        j = d.argmin(1)
        r = np.arange(len(M))
        return C[r, j], self.TFN[faces[r, j]], np.isfinite(d[r, j])

    def matches(self, M, sigma, cos_min):
        """Both match directions with robust (Geman-McClure) weights."""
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
        """Closed-form trimmed similarity ICP (as SurfaceFitter.similarity_icp in fit_nocorr)."""
        for it in range(n_iter):
            A = s * vt @ R.T + t
            NA = nt @ R.T
            cos_min = -1.0 if it < n_iter // 3 else 0.3
            i1, ok1 = compatible_nn(self.tree_S, A, NA, self.NS, cos_min=cos_min)
            i2, ok2 = compatible_nn(cKDTree(A), self.S, self.NS, NA, cos_min=cos_min)
            d1 = np.where(ok1, np.linalg.norm(A - self.S[i1], axis=1), np.inf)
            d2 = np.where(ok2, np.linalg.norm(A[i2] - self.S, axis=1), np.inf)
            ok1 &= d1 <= np.quantile(d1[ok1], keep) if ok1.any() else ok1
            ok2 &= d2 <= np.quantile(d2[ok2], keep) if ok2.any() else ok2
            R, t, s = umeyama(np.concatenate([vt[ok1], vt[i2[ok2]]]),
                              np.concatenate([self.S[i1[ok1]], self.S[ok2]]))
        A = s * vt @ R.T + t
        d1, _ = self.tree_S.query(A)
        d2, _ = cKDTree(A).query(self.S)
        ch = 0.5 * (np.sort(d1)[:int(keep * len(d1))].mean()
                    + np.sort(d2)[:int(keep * len(d2))].mean()) / self.length
        return R, t, s, ch

    def hypotheses(self):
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
            if all(np.degrees(Rotation.from_matrix(hy[2].T @ d[2]).magnitude()) > 20 for d in distinct):
                distinct.append(hy)
        return distinct

    def x_from_similarity(self, R, t, s):
        return self.pack(np.zeros(self.nb), Rotation.from_matrix(R).as_rotvec(), t, np.log(s))

    # --------------------------------------------------------------- S1 coarse
    def mask(self, cols):
        m = torch.zeros(self.nb + 7, dtype=torch.bool)
        m[list(cols)] = True
        m[self.nb:] = True
        return m

    def coarse(self, x, stages, tag=""):
        L = self.length
        tt = lambda a: torch.as_tensor(a, dtype=DT)
        for name, group, n_outer, sigma, w_alpha, cos_min, p2p, lm_iter in stages:
            m = self.mask(self.groups[group])
            for it in range(n_outer):
                M = self.verts_np(x)
                NM, T, NT, w_ms, i_sm, w_sm = self.matches(M, sigma, cos_min)
                T_t, NT_t = tt(T), tt(NT)
                sw_ms = tt(np.sqrt(w_ms / len(M)))
                S_t, NMs_t = tt(self.S), tt(NM[i_sm])
                sw_sm = tt(np.sqrt(w_sm / len(self.S)))
                idx = torch.as_tensor(i_sm)
                a_pt, sa = p2p ** 0.5, w_alpha ** 0.5

                def residual(xx):
                    Mv = self.verts(xx)
                    d = (Mv - T_t) / L
                    e = (Mv[idx] - S_t) / L
                    a = xx[:self.nb]
                    return torch.cat([sw_ms * (d * NT_t).sum(1), ((a_pt * sw_ms)[:, None] * d).reshape(-1),
                                      sw_sm * (e * NMs_t).sum(1), ((a_pt * sw_sm)[:, None] * e).reshape(-1),
                                      sa * a])

                x, cost = levenberg_marquardt(residual, x, n_iter=lm_iter, mask=m, project=self.project)
                self.log.append((f"{tag} {name}", it, cost))
            self.say(f"   [{tag} {name}] cost {cost:.3e}  chamfer {self.chamfer(self.verts_np(x)):.2e}")
        return x

    # ------------------------------------------------------------ S2 non-rigid
    def arap_rotations(self, P, Y):
        """Per-vertex rotation best mapping the 1-ring edges of P onto those of Y."""
        E = self.edges
        ep = P[E[:, 0]] - P[E[:, 1]]
        ey = Y[E[:, 0]] - Y[E[:, 1]]
        C = np.einsum("ea,eb->eab", ep, ey)
        S = np.zeros((len(P), 3, 3))
        np.add.at(S, E[:, 0], C)
        np.add.at(S, E[:, 1], C)
        U, _, Vt = np.linalg.svd(S)
        R = np.einsum("nba,ncb->nac", Vt, U)  # R = V U^T
        flip = np.linalg.det(R) < 0
        if flip.any():
            Vt[flip, 2] *= -1
            R[flip] = np.einsum("nba,ncb->nac", Vt[flip], U[flip])
        return R

    def nonrigid(self, P, levels=None, tag=""):
        """ARAP-ICP starting from (and regularised towards) the coarse fit P (V,3)."""
        levels = self.S2_LEVELS if levels is None else levels
        n = len(P)
        E = self.edges
        D = sp.coo_matrix((np.r_[np.ones(len(E)), -np.ones(len(E))],
                           (np.r_[np.arange(len(E)), np.arange(len(E))], np.r_[E[:, 0], E[:, 1]])),
                          shape=(len(E), n)).tocsr()
        Lap = sp.kron(D.T @ D, sp.eye(3)).tocsr()
        ep = P[E[:, 0]] - P[E[:, 1]]
        L2 = self.length ** 2
        Y = P.copy()
        rows = (3 * np.arange(n)[:, None, None] + np.arange(3)[None, :, None]).repeat(3, 2)
        cols = (3 * np.arange(n)[:, None, None] + np.arange(3)[None, None, :]).repeat(3, 1)
        for lam, n_outer, sigma, cos_min, p2p in levels:
            for it in range(n_outer):
                NM, T, NT, w_ms, i_sm, w_sm = self.matches(Y, sigma, cos_min)
                R = self.arap_rotations(P, Y)
                # ARAP target edge vectors  (R_i + R_j)/2 (p_i - p_j)
                tgt = 0.5 * np.einsum("eab,eb->ea", R[E[:, 0]] + R[E[:, 1]], ep)
                c_arap = lam / len(E) / L2
                # data blocks: w (n n^T + p2p I) per vertex, both match directions
                I3 = np.eye(3)
                Hm = (w_ms / n / L2)[:, None, None] * (np.einsum("na,nb->nab", NT, NT) + p2p * I3)
                H = Hm.copy()
                b = np.einsum("nab,nb->na", Hm, T)
                ns = NM[i_sm]
                Hs = (w_sm / len(self.S) / L2)[:, None, None] * (np.einsum("na,nb->nab", ns, ns) + p2p * I3)
                np.add.at(H, i_sm, Hs)
                np.add.at(b, i_sm, np.einsum("nab,nb->na", Hs, self.S))
                Hd = sp.coo_matrix((H.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * n, 3 * n))
                A = (c_arap * Lap + Hd + 1e-12 * sp.eye(3 * n)).tocsc()
                rhs = c_arap * (D.T @ tgt).ravel() + b.ravel()
                Y = spla.spsolve(A, rhs).reshape(n, 3)
            self.say(f"   [{tag} S2 lambda={lam:g}] chamfer {self.chamfer(Y):.2e}")
        return Y

    # --------------------------------------------------------------- metrics
    def evaluate(self, Y, n_samples=50000, seed=1):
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
        """Funnel: S1a for the n_first best distinct S0 hypotheses, the rest of S1 for the
        n_keep best of those, non-rigid stage for the winner (ranked by surface Chamfer)."""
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
