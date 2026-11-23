"""
Quick orthographic previews (matplotlib only, no OpenGL): flat-shaded meshes drawn
with the painter's algorithm, scans drawn as shaded surface samples.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

# (horizontal axis, vertical axis, direction towards the camera)
VIEWS = {
    "side": (0, 2, np.array([0.0, -1.0, 0.0])),   # looking at the fish's flank
    "top": (0, 1, np.array([0.0, 0.0, 1.0])),     # dorsal view
    "front": (1, 2, np.array([-1.0, 0.0, 0.0])),  # looking at the head
}


def draw_mesh(ax, V, F, view, rgb=(0.55, 0.7, 0.9), vcolors=None):
    a, b, c = VIEWS[view]
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    facing = n @ c
    vis = facing > 0
    depth = -(tri[vis].mean(1) @ c)
    order = np.argsort(-depth)  # far first
    shade = (0.35 + 0.65 * facing[vis])[order, None]
    base = np.asarray(rgb)[None] if vcolors is None else vcolors[F[vis]].mean(1)[order]
    pc = PolyCollection(tri[vis][order][:, :, [a, b]], facecolors=np.clip(base * shade, 0, 1),
                        edgecolors="none", antialiased=False)
    ax.add_collection(pc)
    _frame(ax, V[:, [a, b]])


def draw_points(ax, P, N, view, rgb=(0.85, 0.6, 0.4), s=0.3):
    a, b, c = VIEWS[view]
    facing = N @ c
    vis = facing > 0
    depth = -(P[vis] @ c)
    order = np.argsort(-depth)
    col = np.clip(np.asarray(rgb)[None] * (0.35 + 0.65 * facing[vis][order, None]), 0, 1)
    ax.scatter(P[vis][order, a], P[vis][order, b], c=col, s=s, linewidths=0)
    _frame(ax, P[:, [a, b]])


def _frame(ax, Q):
    lo, hi = Q.min(0), Q.max(0)
    pad = 0.05 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def preview(path, panels, views=("side", "top"), title=None):
    """panels: list of (label, kind, data) with kind 'mesh' -> (V, F[, vcolors]) or
    'points' -> (P, N). Writes a PNG with one row per view and one column per panel."""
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
