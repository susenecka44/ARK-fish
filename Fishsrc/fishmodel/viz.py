"""
Quick orthographic previews (matplotlib only, no OpenGL): flat-shaded meshes drawn
with the painter's algorithm, scans drawn as shaded surface samples.

Rendering model
---------------
* orthographic projection: a view keeps two coordinate axes (e.g. x and z for the
  side view) and drops the third;
* back-face culling: a triangle is drawn only if its normal points towards the
  camera,  n . c > 0  (c = unit vector from the fish towards the camera);
* painter's algorithm: visible triangles are drawn from far to near
  (depth = -(centroid . c)), so near triangles cover far ones;
* flat shading: colour * (0.35 + 0.65 * n . c)  (ambient + head-light diffuse).
"""
import matplotlib

matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# view name -> (horizontal axis, vertical axis, direction towards the camera)
VIEWS = {
    "side": (0, 2, np.array([0.0, -1.0, 0.0])),   # looking at the fish's flank
    "top": (0, 1, np.array([0.0, 0.0, 1.0])),     # dorsal view
    "bottom": (0, 1, np.array([0.0, 0.0, -1.0])),  # ventral view (jaw, pelvic and anal fins)
    "front": (1, 2, np.array([-1.0, 0.0, 0.0])),  # looking at the head
}

# One colour per body region, in the order of template.REGIONS. The trunk is a neutral
# grey, so the head and the fins stand out. The other 8 regions take the 8 slots of a
# colour-blind-checked categorical palette; regions that touch on the mesh (peduncle /
# caudal, head / pectoral fin, peduncle / adipose fin) get well-separated hues.
REGION_HEX = [
    "#257de0",  # head         blue
    "#c2c2c2",  # trunk        neutral grey
    "#f2a600",  # peduncle     yellow
    "#00b894",  # caudal       aqua
    "#f47230",  # pec_fin      orange
    "#ee7fac",  # pelv_fin     magenta
    "#008a17",  # dorsal_fin   green
    "#6a4ce2",  # anal_fin     violet
    "#ec4647",  # adipose_fin  red
]
REGION_COLORS = np.array([to_rgb(h) for h in REGION_HEX])

# sequential (magnitude) colour map: one hue, light -> dark
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", [
    "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

INK, INK2 = "#191919", "#666666"  # primary / secondary text


def region_colors(md, bands=0, band_depth=0.22):
    """Per-vertex colours from the template's body regions.

    Every shape of the model has the template's vertex order, so vertex i gets the
    colour of the region it belongs to on the template in EVERY shape: the colours
    show where the template's head, fins, ... end up in a new fish.

    bands > 0 additionally darkens every other one of `bands` equal slices of the
    template along the body axis (x), a finer correspondence than the regions: a
    stretched band = that slice of the body got longer.

    Parameters
    ----------
    md         : model dict (region_labels, v_template)
    bands      : number of axial bands (0 = plain region colours)
    band_depth : darkening of the odd bands (0..1)

    Returns (V, 3) colours in [0, 1].
    """
    col = REGION_COLORS[np.asarray(md["region_labels"])]
    if bands:
        x = np.asarray(md["v_template"])[:, 0]
        t = (x - x.min()) / np.ptp(x)  # 0 at the snout, 1 at the tail tip
        odd = np.minimum(np.floor(t * bands), bands - 1).astype(int) % 2
        col = col * (1 - band_depth * odd[:, None])
    return col


def region_legend(fig, names, labels=None, **kw):
    """Figure legend with one colour patch per region name (order of template.REGIONS).
    If `labels` (per-vertex region labels) is given, regions that do not occur on the
    template are left out (e.g. the adipose fin of the RainbowTrout rig)."""
    present = set(np.unique(labels).tolist()) if labels is not None else set(range(len(names)))
    handles = [Patch(facecolor=REGION_COLORS[i], edgecolor="none", label=n.replace("_", " "))
               for i, n in enumerate(names) if i in present]
    kw = {"loc": "lower center", "ncol": len(handles), "frameon": False, "fontsize": 9,
          "labelcolor": INK2, **kw}
    return fig.legend(handles=handles, **kw)


def side_key(name):
    """Section name without its side suffix (pectoral_003_L -> pectoral_003): mirror
    pairs share one colour and one legend entry. They never touch on the mesh (they
    sit on opposite sides), so sharing a colour is unambiguous."""
    for s in ("_L", "_R", ".L", ".R"):
        if name.endswith(s):
            return name[:-len(s)]
    return name


def srgb_to_lab(rgb):
    """sRGB in [0, 1] (..., 3) -> CIELAB (D65), where Euclidean distance approximates the
    perceived colour difference:
        linear c = rgb / 12.92 (rgb <= 0.04045)  or  ((rgb + 0.055) / 1.055)^2.4
        XYZ = M c / white,   f(t) = t^(1/3) (t > (6/29)^3)  or  t / (3 (6/29)^2) + 4/29
        L = 116 f(Y) - 16,   a = 500 (f(X) - f(Y)),   b = 200 (f(Y) - f(Z))"""
    rgb = np.asarray(rgb, dtype=float)
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def distinct_palette(n):
    """n mutually distinct colours by farthest-point sampling in CIELAB.

    Candidates: a 9x9x9 sRGB grid, restricted to mid lightness (40 < L < 88, so that
    flat shading stays readable) and some colourfulness (chroma > 22, no greys). Start
    with the candidate closest to a strong red, then repeatedly add the candidate whose
    distance to its nearest already chosen colour is largest. Early colours are the
    most distinct ones. Returns (rgb (n, 3), lab (n, 3))."""
    g = np.linspace(0, 1, 9)
    cand = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    lab = srgb_to_lab(cand)
    ok = (lab[:, 0] > 40) & (lab[:, 0] < 88) & (np.hypot(lab[:, 1], lab[:, 2]) > 22)
    cand, lab = cand[ok], lab[ok]
    first = int(np.argmin(np.linalg.norm(cand - np.array([0.85, 0.15, 0.15]), axis=1)))
    chosen = [first]
    dmin = np.linalg.norm(lab - lab[first], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(dmin))
        chosen.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(lab - lab[i], axis=1))
    return cand[chosen], lab[chosen]


def section_colors(names, adjacency=None):
    """One colour per section, (S, 3) in [0, 1]; mirror pairs (_L/_R) share a colour.

    The distinct sections (after merging mirror pairs) get distinct colours from
    distinct_palette. If the section adjacency is given ((S, S) bool: sections that
    share a mesh edge), the colours are assigned greedily so that NEIGHBOURING sections
    differ most: sections in order of decreasing number of neighbours, each one takes
    the still unused colour whose smallest CIELAB distance to the colours of its
    already coloured neighbours is largest. Without adjacency: palette order.
    """
    keys = [side_key(n) for n in names]
    uniq = list(dict.fromkeys(keys))
    K = len(uniq)
    rgb, lab = distinct_palette(K)
    if adjacency is None:
        pick = list(range(K))
    else:
        kid = np.array([uniq.index(k) for k in keys])
        A = np.zeros((K, K), bool)
        si, sj = np.nonzero(np.asarray(adjacency))
        A[kid[si], kid[sj]] = True
        np.fill_diagonal(A, False)
        pick = [-1] * K
        free = list(range(K))
        for k in sorted(range(K), key=lambda q: -A[q].sum()):
            done = [pick[m] for m in np.nonzero(A[k])[0] if pick[m] >= 0]
            if done:
                score = [np.linalg.norm(lab[done] - lab[c], axis=1).min() for c in free]
                c = free[int(np.argmax(score))]
            else:
                c = free[0]
            pick[k] = c
            free.remove(c)
    return np.array([rgb[pick[uniq.index(k)]] for k in keys])


def section_legend(fig, names, colors, ncol=6, **kw):
    """Figure legend with one entry per section (mirror pairs merged into "<name> L/R")."""
    seen, handles = set(), []
    for n, c in zip(names, colors):
        k = side_key(n)
        if k in seen:
            continue
        seen.add(k)
        label = k + (" L/R" if k != n else "")
        handles.append(Patch(facecolor=c, edgecolor="none", label=label))
    kw = {"loc": "lower center", "ncol": ncol, "frameon": False, "fontsize": 8,
          "labelcolor": INK2, **kw}
    return fig.legend(handles=handles, **kw)


def hex_color(c):
    """(3,) colour in [0, 1] -> '#rrggbb'."""
    return to_hex(np.clip(c, 0, 1))


def mesh_limits(Vs, view, pad=0.05):
    """Common axis limits for several meshes drawn in one view, so that they are drawn
    at the same scale: ((xmin, xmax), (ymin, ymax)) of all vertices, +pad margin."""
    a, b, _ = VIEWS[view]
    Q = np.concatenate([np.asarray(V)[:, [a, b]] for V in Vs])
    lo, hi = Q.min(0), Q.max(0)
    p = pad * (hi - lo).max()
    return (lo[0] - p, hi[0] + p), (lo[1] - p, hi[1] + p)


def draw_mesh(ax, V, F, view, rgb=(0.55, 0.7, 0.9), vcolors=None, lims=None, ambient=0.35):
    """Draw a flat-shaded triangle mesh into a matplotlib axis.

    Parameters
    ----------
    ax      : matplotlib axis
    V, F    : (n, 3) vertices, (m, 3) triangles
    view    : key of VIEWS
    rgb     : base colour (used if vcolors is None)
    vcolors : optional (n, 3) per-vertex colours (averaged per triangle), e.g. error maps
    lims    : optional fixed axis limits (see mesh_limits); default: fit this mesh
    ambient : shade = ambient + (1 - ambient) * n.c; raise it (e.g. 0.7) for heat maps,
              so that the shading does not hide the colour scale
    """
    a, b, c = VIEWS[view]
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    facing = n @ c  # cosine between face normal and camera direction
    vis = facing > 0  # back-face culling
    depth = -(tri[vis].mean(1) @ c)  # larger = farther from the camera
    order = np.argsort(-depth)  # far first
    shade = (ambient + (1 - ambient) * facing[vis])[order, None]
    base = np.asarray(rgb)[None] if vcolors is None else vcolors[F[vis]].mean(1)[order]
    pc = PolyCollection(tri[vis][order][:, :, [a, b]], facecolors=np.clip(base * shade, 0, 1),
                        edgecolors="none", antialiased=False)
    ax.add_collection(pc)
    _frame(ax, V[:, [a, b]], lims)


def draw_points(ax, P, N, view, rgb=(0.85, 0.6, 0.4), s=0.3):
    """Draw oriented surface samples (P, N) as shaded dots: same culling, depth order
    and shading as draw_mesh. Used for the scans (hundreds of thousands of triangles
    would be slow to draw; 200k shaded points look the same)."""
    a, b, c = VIEWS[view]
    facing = N @ c
    vis = facing > 0
    depth = -(P[vis] @ c)
    order = np.argsort(-depth)
    col = np.clip(np.asarray(rgb)[None] * (0.35 + 0.65 * facing[vis][order, None]), 0, 1)
    ax.scatter(P[vis][order, a], P[vis][order, b], c=col, s=s, linewidths=0)
    _frame(ax, P[:, [a, b]])


def _frame(ax, Q, lims=None):
    """Fit the axis limits to the 2D points Q (+5 % margin), or use the given
    ((xmin, xmax), (ymin, ymax)); equal aspect, no axes."""
    if lims is None:
        lo, hi = Q.min(0), Q.max(0)
        pad = 0.05 * (hi - lo).max()
        lims = (lo[0] - pad, hi[0] + pad), (lo[1] - pad, hi[1] + pad)
    ax.set_xlim(*lims[0])
    ax.set_ylim(*lims[1])
    ax.set_aspect("equal")
    ax.axis("off")


def preview(path, panels, views=("side", "top"), title=None):
    """Write a PNG grid: one row per view, one column per panel.

    Parameters
    ----------
    path   : output PNG path
    panels : list of (label, kind, data)
               kind "mesh"   -> data = (V, F) or (V, F, vertex_colours)
               kind "points" -> data = (P, N)  surface samples with normals
    views  : tuple of VIEWS keys
    title  : optional figure title
    """
    fig, axes = plt.subplots(len(views), len(panels), figsize=(4.2 * len(panels), 2.4 * len(views)),
                             squeeze=False)
    for j, (label, kind, data) in enumerate(panels):
        for i, view in enumerate(views):
            ax = axes[i, j]
            if kind == "mesh":
                draw_mesh(ax, data[0], data[1], view, vcolors=data[2] if len(data) > 2 else None)
            else:
                draw_points(ax, data[0], data[1], view)
            if i == 0:
                ax.set_title(label, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
