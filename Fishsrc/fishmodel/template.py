"""
Template-side precomputation: body regions, bone sections, mirror map, mesh graph
and the analytic "part scaling" shape basis (partdirs).

Coordinate frame of the template (kept for the whole model)
-----------------------------------------------------------
    x = body axis        (head at -x, tail at +x)
    y = left / right     (the sagittal = mirror plane is y = 0; _L bones at y < 0)
    z = dorsal / ventral (back at +z, belly at -z)
The template is the RainbowTrout mesh of Fishies.blend in its rest pose
(Fishsrc/data/RainbowTrout_rest.ply, written by blender/export_rest_template.py);
the old artist trout (BaselineFish.ply, `Fish` rig) is still supported.

Sections (fine, one per bone)
-----------------------------
The PLY stores one skinning-weight channel per bone of the rig. Every bone that
carries weight becomes one SECTION (a helper bone "<name>_end" is merged into
<name>). A vertex belongs to the section of its largest weight, a triangle to the
section with the largest summed weight of its three corners. For the RainbowTrout
rig that gives 42 sections: head, jaw, eye_L/R, gill_001..003_L/R, spine_001..006,
tail, tail_001..005 (caudal fin rays), anal_001..003, dorsal_001..003,
pelvic_001..002_L/R, pectoral_001..005_L/R.

Regions (coarse, groups of sections)
------------------------------------
The sections are grouped into 9 body regions (region_of_bone):
    axial (head -> tail):  head, trunk, peduncle (narrow part before the tail fin),
                           caudal (tail fin)
    fins:                  pec_fin (pectoral, paired), pelv_fin (pelvic, paired),
                           dorsal_fin, anal_fin, adipose_fin
A rig without a bone for a region (the RainbowTrout rig has no adipose-fin bone)
simply leaves that region empty. The regions drive the analytic shape basis
(partdirs), the fin mask and the region colours. The weights are used ONLY as
body-part labels here (no skinning, no pose).

partdirs (the analytic shape basis)
-----------------------------------
A small linear basis of "obvious" fish shape changes, the counterpart of SMAL's
per-part shape model (GLoSS) used to get a good coarse fit before the free-form
registration:
    v(alpha) = v_template + sum_k alpha_k * partdirs[:, :, k]
Every column is the displacement field of a unit RELATIVE change (alpha = 0.1
means "10 % longer / higher / wider / bigger"), see build_partdirs.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

REGIONS = ["head", "trunk", "peduncle", "caudal",
           "pec_fin", "pelv_fin", "dorsal_fin", "anal_fin", "adipose_fin"]
AXIAL = ["head", "trunk", "peduncle", "caudal"]  # ordered from head to tail along +x
FINS = ["pec_fin", "pelv_fin", "dorsal_fin", "anal_fin", "adipose_fin"]
PAIRED_FINS = ["pec_fin", "pelv_fin"]  # one on each side (y < 0 and y > 0)


def region_of_bone(name):
    """Body region of a bone, decided from its name. Two rigs are supported.

    RainbowTrout rig (RainbowTrout_Skeleton, lower-case names)
        pectoral_*                   -> pec_fin
        pelvic_*                     -> pelv_fin
        dorsal_*                     -> dorsal_fin
        anal_*                       -> anal_fin
        tail_001 .. tail_005         -> caudal   (centre ray, upper and lower lobe)
        spine_006, tail              -> peduncle (behind the dorsal and anal fins)
        spine_001 .. spine_005       -> trunk
        head, jaw, eye_*, gill_*     -> head
    old artist-trout rig (`Fish` armature, BaselineFish.ply)
        PecFin*, PelvFin*, DorsFin*, AnalFin*, AdipFin*  -> the fin regions
        TailA*, TailB*, Tail5..7     -> caudal
        Tail2..4                     -> peduncle
        Spine1..3, Tail1             -> trunk
        anything else                -> head     (Head*, Jaw*, Mouth*, Gill*, Eye*, Neck*)
    A trailing "_end" (leaf helper bone) is ignored: it belongs to its parent bone.
    """
    n = name.lower()
    if n.endswith("_end"):
        n = n[:-4]
    if n.startswith("pec"):  # PecFin*, pectoral_*
        return "pec_fin"
    if n.startswith("pelv"):  # PelvFin*, pelvic_*
        return "pelv_fin"
    if n.startswith("dors"):  # DorsFin*, dorsal_*
        return "dorsal_fin"
    if n.startswith("anal"):  # AnalFin*, anal_*
        return "anal_fin"
    if n.startswith("adip"):  # AdipFin*
        return "adipose_fin"
    # old rig: TailA*/TailB* (caudal rays), Tail1..7, Spine1..3
    if n.startswith(("taila", "tailb")) or n in ("tail5", "tail6", "tail7"):
        return "caudal"
    if n in ("tail2", "tail3", "tail4"):
        return "peduncle"
    if n in ("spine1", "spine2", "spine3", "tail1"):
        return "trunk"
    # RainbowTrout rig: tail_001..005 (caudal rays), tail, spine_001..006
    if n.startswith("tail_"):
        return "caudal"
    if n in ("tail", "spine_006"):
        return "peduncle"
    if n.startswith("spine_"):
        return "trunk"
    return "head"  # head, jaw, eye_*, gill_*  /  Head*, Jaw*, Mouth*, Gill*, Eye*, Neck*


def mirror_name(name):
    """Name of the mirror-image bone/section: swaps a trailing _L/_R (or .L/.R);
    names without a side suffix (head, spine_003, ...) are their own mirror."""
    for a, b in (("_R", "_L"), ("_L", "_R"), (".R", ".L"), (".L", ".R")):
        if name.endswith(a):
            return name[:-len(a)] + b
    return name


def section_of_bone(name):
    """Section a bone's weights go to: the bone itself, or for a leaf helper bone
    "<name>_end" its parent <name>."""
    return name[:-4] if name.lower().endswith("_end") else name


def symmetric_weights(W, bone_names, sym):
    """Mirror-symmetrise skinning weights.

        W_sym[i, j] = 1/2 ( W[i, j] + W[sym[i], mirror(j)] )

    where mirror(j) is the bone with the opposite side suffix (or j itself). The
    rows still sum to 1. Artist rigs are rarely painted exactly symmetric (the
    RainbowTrout rig differs by up to 0.28 between left and right); symmetric
    weights give mirror-consistent sections (section of sym[i] = mirror of the
    section of i).
    """
    swap = [bone_names.index(mirror_name(n)) if mirror_name(n) in bone_names else j
            for j, n in enumerate(bone_names)]
    return 0.5 * (W + W[sym][:, swap])


def bone_sections(weights, bone_names):
    """One section per bone that carries skinning weight.

        S[i, s] = sum_{bones j with section_of_bone(j) = s} weights[i, j]
        S[i, :] /= sum_s S[i, s]

    Sections are ordered by the first appearance of their bone in the PLY (the
    vertex-group order of the rig); sections with zero total weight are dropped.

    Returns (section names, (V, S) soft section masks).
    """
    names, cols = [], []
    for j, b in enumerate(bone_names):
        s = section_of_bone(b)
        if s not in names:
            names.append(s)
            cols.append(np.zeros(weights.shape[0]))
        cols[names.index(s)] = cols[names.index(s)] + weights[:, j]
    S = np.stack(cols, 1)
    keep = S.sum(0) > 0
    names = [n for n, k in zip(names, keep) if k]
    S = S[:, keep]
    return names, S / S.sum(1, keepdims=True).clip(1e-12)


def label_adjacency(edges, labels, n):
    """(n, n) bool: A[a, b] = True if a mesh edge joins a vertex labelled a and one
    labelled b (a != b), i.e. the two segments touch on the surface."""
    la, lb = labels[edges[:, 0]], labels[edges[:, 1]]
    A = np.zeros((n, n), bool)
    A[la, lb] = True
    A[lb, la] = True
    np.fill_diagonal(A, False)
    return A


def face_labels(f, masks):
    """Label of every triangle: the column with the largest summed mask over its
    three corners,  argmax_s (M[a, s] + M[b, s] + M[c, s])."""
    return np.asarray(masks)[f].sum(1).argmax(1)


def region_masks(weights, bone_names):
    """Soft region membership of every vertex.

        M[i, r] = sum_{bones j in region r} weights[i, j]
        M[i, :] /= sum_r M[i, r]          (rows sum to 1)

    Parameters
    ----------
    weights    : (V, B) skinning weights
    bone_names : list of B bone names

    Returns
    -------
    (V, 9) array, columns in the order of REGIONS. argmax(1) gives a hard label.
    """
    M = np.zeros((weights.shape[0], len(REGIONS)))
    for j, b in enumerate(bone_names):
        M[:, REGIONS.index(region_of_bone(b))] += weights[:, j]
    return M / M.sum(1, keepdims=True).clip(1e-12)


# ----------------------------------------------------------------------- mesh graph


def mesh_edges(f):
    """Unique undirected edges (E, 2) of a triangle mesh, each stored as (i, j), i < j.
    Every triangle (a, b, c) contributes its three sides (a,b), (b,c), (c,a)."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def adjacency(edges, n):
    """Sparse symmetric (n, n) adjacency matrix: A[i, j] = A[j, i] = 1 for every edge."""
    A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return (A + A.T).tocsr()


def smooth(x, A, iters):
    """Uniform Laplacian smoothing of a per-vertex quantity x ((V,) or (V, C)):

        x_i <- 1/2 * ( x_i + (1/deg_i) * sum_{j in N(i)} x_j )

    repeated `iters` times (half step towards the neighbour average, which keeps
    the smoothing stable). Used to soften the region masks so that region borders
    are gradual instead of a hard step from one vertex to the next.
    """
    deg = np.asarray(A.sum(1)).ravel().clip(1)  # number of neighbours of every vertex
    for _ in range(iters):
        x = 0.5 * (x + (A @ x) / (deg[:, None] if x.ndim == 2 else deg))
    return x


def vertex_areas(v, f):
    """Area represented by every vertex: one third of the area of every incident
    triangle (barycentric dual area).

        area(t) = 1/2 |(b - a) x (c - a)|,   A_i = sum_{t contains i} area(t) / 3

    The template's vertex density is very uneven (the head has ~65 % of the
    vertices), so these areas are used to weight per-vertex terms.
    """
    a = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    out = np.zeros(len(v))
    for i in range(3):
        np.add.at(out, f[:, i], a / 3)
    return out


def mirror_map(v):
    """Vertex correspondence of the left/right mirror symmetry.

        sym[i] = argmin_j | v_j - (x_i, -y_i, z_i) |
        err[i] = that minimal distance

    For the (exactly symmetric) template err <= 1.6e-7 and sym is an involution
    (sym[sym[i]] = i). Mirroring a per-vertex field d is then
        mirror(d)[i] = (d_x, -d_y, d_z)[sym[i]].
    """
    d, idx = cKDTree(v).query(v * np.array([1.0, -1.0, 1.0]))
    return idx, d


# --------------------------------------------------------------- analytic basis


def _sig(x):
    """Logistic sigmoid 1 / (1 + exp(-x)), written with tanh (no overflow)."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def axial_boundaries(v, labels, edges):
    """x positions of the three transitions head|trunk, trunk|peduncle, peduncle|caudal.

    For each consecutive pair of axial regions (r0, r1), take every mesh edge with
    one end labelled r0 and the other r1 (the edges that cross the border) and
    average the x coordinate of their end points. If there is no such edge, fall
    back to the middle of the gap between the two regions.

    Returns (3,) array, increasing (the head is at -x).
    """
    b = []
    for r0, r1 in zip(AXIAL[:-1], AXIAL[1:]):
        i0, i1 = REGIONS.index(r0), REGIONS.index(r1)
        la, lb = labels[edges[:, 0]], labels[edges[:, 1]]
        cross = ((la == i0) & (lb == i1)) | ((la == i1) & (lb == i0))
        if cross.any():
            b.append(v[edges[cross]].reshape(-1, 3)[:, 0].mean())
        else:
            b.append(0.5 * (v[labels == i0, 0].max() + v[labels == i1, 0].min()))
    return np.array(b)


def midline(v, labels, n_bins=60):
    """Height of the body midline as a function of x:  z_mid(x).

    Only axial vertices (head, trunk, peduncle, caudal; no paired/median fins) are
    used. The body is cut into `n_bins` slices along x; in every slice with at
    least 3 vertices
        x_c = mean x of the slice,   z_c = (max z + min z) / 2   (centre of the section)
    The z_c curve is smoothed by a 5-point moving average and returned as a
    function q -> np.interp(q, x_c, z_c) (constant extrapolation at the ends).

    Needed because "make the body higher" must scale z about the body centre line,
    not about z = 0.
    """
    axial = np.isin(labels, [REGIONS.index(r) for r in AXIAL])
    x, z = v[axial, 0], v[axial, 2]
    edges = np.linspace(x.min(), x.max(), n_bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)  # slice index of every vertex
    cx, cz = [], []
    for i in range(n_bins):
        s = idx == i
        if s.sum() >= 3:
            cx.append(x[s].mean())
            cz.append(0.5 * (z[s].max() + z[s].min()))
    cx, cz = np.array(cx), np.array(cz)
    cz = np.convolve(np.pad(cz, 2, mode="edge"), np.ones(5) / 5, mode="valid")  # light smoothing
    return lambda q: np.interp(q, cx, cz)


def build_partdirs(v, labels, masks, edges, sym):
    """Linear "part scaling" basis (V, 3, 11 + number of fins present) and column names
    (16 columns with all five fins; 15 for the RainbowTrout rig, which has no adipose fin).

    Smooth segment windows
    ----------------------
    The axial segments are [lo_r, hi_r] with lo = (-inf, b1, b2, b3) and
    hi = (b1, b2, b3, +inf), b = axial_boundaries. Instead of a hard 0/1 indicator
    every segment has a smooth window
        w_r(x) = sig((x - lo_r) / tau) - sig((x - hi_r) / tau),   tau = 0.03 * L
    (the first term is 1 for lo = -inf, the second 0 for hi = +inf). Neighbouring
    windows share their sigmoid, so  sum_r w_r(x) = 1  for every x (partition of
    unity): no cracks, no double counting at segment borders.

    Columns (each is the displacement for a unit relative change alpha_k = 1)
    -------------------------------------------------------------------------
    len_<r>     (4)  d_x(x) = integral_{x_grid_start}^{x} w_r(u) du,  d_y = d_z = 0
                     -> 0 in front of segment r, grows linearly inside it, equals the
                        segment length behind it: the segment gets longer and
                        everything behind it shifts back (a smooth ramp, no kink).
                        The constant part (the integral already accumulated at the
                        nose for the head segment) is a pure translation and is
                        absorbed by the fitted translation t.
    height_<r>  (4)  d_z = w_r(x) * (z - z_mid(x))
                     -> scales the height about the body midline inside segment r.
                        Fins sitting on the segment move with it (stay attached).
    width_<r>   (3)  d_y = w_r(x) * y          (head, trunk, peduncle; the tail fin
                     -> scales the width about the mirror plane y = 0   has ~no width)
    size_<fin>  (<=5) d = m_fin(i) * (v_i - foot(v_i))   (one per fin that has vertices)
                     -> the fin grows AWAY FROM ITS BASE LINE; base vertices have
                        v ~ foot and do not move, so the fin never tears off.
                        foot(v) = soft closest point on the fin base (see below).
                        m_fin = smoothed fin mask (both sides for paired fins).
                        (An earlier version scaled about the fin centroid; that
                        sheared the base and failed the smoothness test.)

    Fin base and foot point
    -----------------------
        base   = fin vertices that have an edge to a non-fin vertex (attachment line)
        foot(v)= sum_j g_j b_j / sum_j g_j over the 8 nearest base vertices b_j,
                 g_j = exp(-1/2 ((d_j - d_min) / h)^2),
                 h   = median spacing of the base vertices
        (a Gaussian-weighted "nearest base point", smooth across the fin)

    Finally the basis is made exactly mirror symmetric,
        B <- 1/2 (B + mirror(B)),  mirror(B)[i] = B[sym[i]] * (1, -1, 1),
    removing the 1e-7 round-off of the template's symmetry.

    Parameters
    ----------
    v      : (V, 3) template vertices
    labels : (V,)   hard region labels (indices into REGIONS)
    masks  : (V, 9) soft region masks (smoothed)
    edges  : (E, 2) mesh edges
    sym    : (V,)   mirror map

    Returns
    -------
    B     : (V, 3, K) basis
    names : list of K column names
    """
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    L = x.max() - x.min()  # template length (x extent, incl. fins)
    tau = 0.03 * L  # width of the soft segment transitions
    b = axial_boundaries(v, labels, edges)
    lo = np.r_[-np.inf, b]
    hi = np.r_[b, np.inf]

    def window(q, r):
        """Smooth indicator w_r(q) of axial segment r (see docstring above)."""
        a = 1.0 if np.isinf(lo[r]) else _sig((q - lo[r]) / tau)
        c = 0.0 if np.isinf(hi[r]) else _sig((q - hi[r]) / tau)
        return a - c

    # fine x grid (a bit beyond the mesh) on which the length ramps are integrated
    grid = np.linspace(x.min() - 0.05 * L, x.max() + 0.05 * L, 4001)
    zmid = midline(v, labels)
    cols, names = [], []
    for r, name in enumerate(AXIAL):  # length: d_x(x) = integral of the window up to x
        # cumulative trapezoid rule: ramp[k] = sum_{i<k} (w(g_i) + w(g_{i+1}))/2 * (g_{i+1} - g_i)
        ramp = np.concatenate([[0], np.cumsum(0.5 * (window(grid[1:], r) + window(grid[:-1], r))
                                              * np.diff(grid))])
        d = np.zeros_like(v)
        d[:, 0] = np.interp(x, grid, ramp)
        cols.append(d), names.append(f"len_{name}")
    for r, name in enumerate(AXIAL):  # height about the midline: d_z = w_r(x) (z - z_mid(x))
        d = np.zeros_like(v)
        d[:, 2] = window(x, r) * (z - zmid(x))
        cols.append(d), names.append(f"height_{name}")
    for r, name in enumerate(AXIAL[:3]):  # width about y = 0: d_y = w_r(x) y  (no caudal)
        d = np.zeros_like(v)
        d[:, 1] = window(x, r) * y
        cols.append(d), names.append(f"width_{name}")
    for fin in FINS:  # fin size: the fin grows away from its base line (base stays put)
        k = REGIONS.index(fin)
        own = labels == k  # vertices of this fin
        if not own.any():  # the rig has no bone for this fin (e.g. no adipose fin): no column
            continue
        base = np.zeros(len(v), bool)
        e_own = own[edges[:, 0]] != own[edges[:, 1]]  # edges leaving the fin
        base[edges[e_own].ravel()] = True
        base &= own  # fin-side end points of those edges = attachment line
        bpts = v[base]
        # soft closest point on the base line (Gaussian-weighted nearest base vertices)
        kk = min(8, len(bpts))
        dist, nn = cKDTree(bpts).query(v, k=kk)  # (V, kk) distances / indices into bpts
        # typical base spacing: for a base vertex dist[:, 0] = 0 (itself), dist[:, 1] = next one
        h = np.median(dist[base, 1]) if kk > 1 else 1.0
        g = np.exp(-0.5 * ((dist - dist[:, :1]) / max(h, 1e-9)) ** 2)  # weight relative to nearest
        foot = (g[..., None] * bpts[nn]).sum(1) / g.sum(1, keepdims=True)
        m = masks[:, k]  # smoothed fin mask (0 on the body, 1 on the fin)
        cols.append(m[:, None] * (v - foot)), names.append(f"size_{fin}")
    B = np.stack(cols, 2)  # (V, 3, K)
    # exact mirror symmetry (template is symmetric to 1e-7; remove the round-off)
    Bm = B[sym] * np.array([1.0, -1.0, 1.0])[None, :, None]
    return 0.5 * (B + Bm), names


def build_template(base, skeleton=None, name=None):
    """Assemble the template model dictionary from the cleaned template mesh.

    Steps
    -----
    1. mirror map of the mesh; if the mesh is mirror symmetric (error < 1e-4 of its
       length) the skinning weights are symmetrised (symmetric_weights);
    2. sections: one per weighted bone (bone_sections); vertex label = argmax of the
       section masks, triangle label = face_labels;
    3. regions: every section belongs to the region of its bone (region_of_bone),
       a vertex's region label is the region of its section (so the region map is
       exactly a coarser version of the section map); the soft region masks are the
       summed weights, Laplacian-smoothed 3 times (used by partdirs);
    4. analytic basis partdirs, fin mask, areas, edges.

    Parameters
    ----------
    base     : dict returned by io.load_baseline (v, f, weights, bone_names, vt, ft, ...)
    skeleton : optional dict from <name>_skeleton.json (bones with name, parent, head,
               tail; stored as is, for adding the rig later)
    name     : template name (e.g. "RainbowTrout"); scans with this name are skipped

    Returns
    -------
    dict with
      v_template      (V, 3)     the template mesh (welded, rest pose)
      f               (F, 3)     triangles
      shapedirs       (V, 3, 0)  empty: no learned (PCA) shape space yet
      partdirs        (V, 3, K)  analytic part-scaling basis, part_names its names
      region_names    the 9 region names (REGIONS)
      region_labels   (V,)       region of every vertex (= region of its section)
      region_masks    (V, 9)     soft masks, Laplacian-smoothed 3 times, rows sum 1
      fin_mask        (V,)       True for fins AND the caudal fin (= "not body")
      bone_names      (B,)       weight channels of the PLY (bones of the rig)
      weights         (V, B)     skinning weights used for sections / regions
                                 (mirror-symmetrised if the mesh is symmetric)
      weights_blender (V, B)     the original weights of the rig
      section_names   (S,)       one section per weighted bone
      section_masks   (V, S)     soft section membership (rows sum 1)
      section_labels  (V,)       section of every vertex
      section_face_labels (F,)   section of every triangle
      section_regions (S,)       region index of every section
      section_mirror  (S,)       index of the mirror section (_L <-> _R, else itself)
      skeleton                   bones of the rig (or None)
      sym_vertex_map  (V,)       mirror map; sym_error its largest matching error
      edges           (E, 2)     mesh edges
      vertex_area     (V,)       per-vertex dual area
      vt, ft                     UVs (texture mesh) and texture triangles
      ply_to_vertex   (N,)       PLY vertex -> template vertex
      template_length float      x extent of the template (incl. fins)
      template_name   str
    """
    v, f = base["v"], base["f"]
    names = list(base["bone_names"])
    edges = mesh_edges(f)
    A = adjacency(edges, len(v))
    sym, sym_err = mirror_map(v)
    L = float(v[:, 0].max() - v[:, 0].min())
    W = base["weights"]
    if sym_err.max() < 1e-4 * L:  # symmetric mesh -> make the weights symmetric too
        W = symmetric_weights(W, names, sym)
    # ---- sections: one per weighted bone
    sec_names, sec_masks = bone_sections(W, names)
    sec_labels = sec_masks.argmax(1)
    sec_regions = np.array([REGIONS.index(region_of_bone(s)) for s in sec_names])
    sec_mirror = np.array([sec_names.index(mirror_name(s)) if mirror_name(s) in sec_names else i
                           for i, s in enumerate(sec_names)])
    # ---- regions: groups of sections
    masks = region_masks(W, names)
    labels = sec_regions[sec_labels]
    soft = smooth(masks, A, 3)
    soft = soft / soft.sum(1, keepdims=True)
    partdirs, part_names = build_partdirs(v, labels, soft, edges, sym)
    fin_mask = np.isin(labels, [REGIONS.index(r) for r in FINS + ["caudal"]])
    return {
        "v_template": v,
        "f": f,
        "shapedirs": np.zeros((len(v), 3, 0)),
        "partdirs": partdirs,
        "part_names": part_names,
        "region_names": REGIONS,
        "region_labels": labels,
        "region_masks": soft,
        "fin_mask": fin_mask,
        "bone_names": names,
        "weights": W,
        "weights_blender": base["weights"],
        "section_names": sec_names,
        "section_masks": sec_masks,
        "section_labels": sec_labels,
        "section_face_labels": face_labels(f, sec_masks),
        "section_regions": sec_regions,
        "section_mirror": sec_mirror,
        "skeleton": skeleton,
        "sym_vertex_map": sym,
        "sym_error": float(sym_err.max()),
        "edges": edges,
        "vertex_area": vertex_areas(v, f),
        "vt": base["vt"],
        "ft": base["ft"],
        "ply_to_vertex": base["ply_to_vertex"],
        "template_length": L,
        "template_name": name,
    }
