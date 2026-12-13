"""
Visualise the PCA shape space, with every vertex coloured by its template body region.

    python Fishsrc/visualize_pca.py [--model Fishsrc/models/fish_model.pkl]
                                    [--n-random 5] [--seed 0] [--bands 0]

Why the colours mean something: every shape of the model has the template's vertex
order (that is what the registration provides), so vertex i is the same point of the
fish in every shape. Vertex i keeps the colour of its template region (head, trunk,
peduncle, caudal, pectoral / pelvic / dorsal / anal / adipose fin) in every shape, so
the colours show where each part of the template ends up, along a principal
component or in a newly generated fish.

Writes to Fishsrc/results/pca_viz/:
    pca_overview.png         explained variance; training and random fish in beta space
    pc_sweep.png             every PC at -2, -1, 0, +1, +2 sigma, coloured by region
    pc_displacement.png      on the mean: how far each vertex moves for +1 sigma of a PC
    random_fish.png          the mean and random fish (beta ~ N(0, I)), coloured by region
    mean_regions.ply, pc<k>_{minus,plus}2sigma_regions.ply, random_<i>_regions.ply
                             the same meshes with region colours (MeshLab / Blender)
    pc<k>_displacement.ply   the mean coloured by the displacement of PC k
    pca_viewer.html          interactive 3D viewer (open in a browser): one slider per
                             PC, the training fish as presets, region / band /
                             displacement colouring (fishmodel/viewer.py)
    fish_pca.json            the viewer's data, for hosting fishmodel/pca_viewer.html

The random fish use the same seed and draws as demo.py, so random_<i> here is the
same fish as demo.py's random_<i>.ply.
--bands N also darkens every other one of N slices of the template along the body
axis: a finer correspondence than the regions (a longer band = that slice of the
body got longer).
"""
import argparse
import os

import numpy as np

from fishmodel import MODEL_DIR, RESULT_DIR
from fishmodel.io import load_model, write_ply_colors
from fishmodel.model import model_vertices_np
from fishmodel.viewer import write_viewer
from fishmodel.viz import (INK, INK2, SEQ_CMAP, draw_mesh, mesh_limits, plt, region_colors,
                           region_legend)

SIGMAS = (-2, -1, 0, 1, 2)  # columns of the PC sweep, in standard deviations
VIEWS = ("side", "top")
TRAIN_HEX, RANDOM_HEX = "#257de0", "#f47230"  # categorical slots 1 and 2
GRID_HEX, AXIS_HEX = "#e7e7e7", "#c2c2c2"


def sigma_label(s):
    """Column title of the PC sweep: -2 -> '-2σ', 0 -> 'mean'."""
    return "mean" if s == 0 else f"{s:+d}σ".replace("-", "−")


def pairs_of(K):
    """Components shown against each other in beta space: (1, 2), (3, 4), ...; an odd
    last component is shown against the one before it. Indices are 0-based."""
    p = [(i, i + 1) for i in range(0, K - 1, 2)]
    if K > 1 and K % 2:
        p.append((K - 2, K - 1))
    return p


def style_axes(ax):
    """Recessive chart chrome: hairline grid, light spines, secondary-ink ticks."""
    ax.grid(True, color=GRID_HEX, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS_HEX)
    ax.tick_params(colors=INK2, labelsize=8)


def place_labels(ax, items, avoid, extra=()):
    """Label points without overlaps. For every (text, (x, y), text kwargs) in `items`,
    try a few offsets around the point and keep the first whose box hits neither an
    earlier label, a marker (data points `avoid`) nor an `extra` text; if none is
    free, use the first offset. Call after the final layout (boxes are in pixels)."""
    from matplotlib.transforms import Bbox

    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = [Bbox.from_bounds(px - 7, py - 7, 14, 14) for px, py in ax.transData.transform(avoid)]
    boxes += [t.get_window_extent(rend) for t in extra]
    offsets = [(6, 4, "left", "bottom"), (6, -4, "left", "top"), (-6, 4, "right", "bottom"),
               (-6, -4, "right", "top"), (0, 8, "center", "bottom"), (0, -8, "center", "top"),
               (14, 0, "left", "center"), (-14, 0, "right", "center")]

    def put(text, xy, kw, off):
        dx, dy, ha, va = off
        t = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, **kw)
        return t, t.get_window_extent(rend).expanded(1.04, 1.1)

    for text, xy, kw in items:
        for off in offsets:
            t, bb = put(text, xy, kw, off)
            if not any(bb.overlaps(b) for b in boxes):
                break
            t.remove()
        else:
            t, bb = put(text, xy, kw, offsets[0])
        boxes.append(bb)


def plot_overview(path, md, rand_betas):
    """Explained variance per component, and the training fish (filled) and the random
    fish (hollow) as points in beta space, with the 1 sigma and 2 sigma circles of the
    prior beta ~ N(0, I). Training betas have mean 0 and variance 1 per component by
    construction (shape_space.pca)."""
    K = md["shapedirs"].shape[2]
    evr = 100 * np.asarray(md["explained_variance_ratio"])
    tb, names = np.asarray(md["train_betas"]), list(md["train_names"])
    pairs = pairs_of(K)
    fig, axes = plt.subplots(1, 1 + len(pairs), figsize=(4.4 * (1 + len(pairs)), 4.4), squeeze=False)
    axes = axes[0]

    ax = axes[0]
    x = np.arange(K)
    ax.bar(x, evr, width=0.6, color=TRAIN_HEX)
    for k in range(K):
        ax.text(k, evr[k] + 0.8, f"{evr[k]:.1f} %", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x, [f"PC{k + 1}\ncum. {c:.0f} %" for k, c in enumerate(np.cumsum(evr))])
    ax.set_ylim(0, evr.max() * 1.15 + 1)
    ax.set_ylabel("explained variance (%)", fontsize=9, color=INK2)
    ax.set_title("variance explained per component", fontsize=10, color=INK)
    style_axes(ax)
    ax.grid(axis="x", visible=False)

    th = np.linspace(0, 2 * np.pi, 200)
    to_label = []  # (axis, labels, points to keep clear, other texts to keep clear)
    for ax, (i, j) in zip(axes[1:], pairs):
        circ = []
        for r in (1, 2):
            ax.plot(r * np.cos(th), r * np.sin(th), color=AXIS_HEX, lw=1, ls="--", zorder=1)
            circ.append(ax.text(r * np.cos(np.pi / 4), r * np.sin(np.pi / 4), f" {r}σ", fontsize=8,
                                color=INK2, ha="left", va="bottom"))
        if len(rand_betas):
            ax.scatter(rand_betas[:, i], rand_betas[:, j], s=44, facecolors="white",
                       edgecolors=RANDOM_HEX, lw=1.6, zorder=3, label="random fish, β ~ N(0, I)")
        ax.scatter(tb[:, i], tb[:, j], s=56, color=TRAIN_HEX, edgecolors="white", lw=1.6, zorder=4,
                   label="training fish")
        labels = [(n, (b[i], b[j]), {"fontsize": 8, "color": INK}) for n, b in zip(names, tb)]
        labels += [(f"r{n}", (b[i], b[j]), {"fontsize": 8, "color": INK2}) for n, b in enumerate(rand_betas)]
        pts = np.concatenate([tb[:, [i, j]], rand_betas[:, [i, j]]]) if len(rand_betas) else tb[:, [i, j]]
        to_label.append((ax, labels, pts, circ))
        lim = max(2.4, 1.15 * np.abs(pts).max())
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel(f"β{i + 1}  (PC{i + 1}, {evr[i]:.0f} %)", fontsize=9, color=INK2)
        ax.set_ylabel(f"β{j + 1}  (PC{j + 1}, {evr[j]:.0f} %)", fontsize=9, color=INK2)
        ax.set_title(f"fish in beta space: PC{i + 1} vs PC{j + 1}", fontsize=10, color=INK)
        style_axes(ax)
    if pairs:
        h, lab = axes[1].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=9,
                   labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ax, labels, pts, circ in to_label:  # after the layout: label boxes are in pixels
        place_labels(ax, labels, pts, circ)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def sweep_shapes(md):
    """{(k, s): vertices of  mean + s * sigma_k * pc_k}  for every PC k and s in SIGMAS."""
    K = md["shapedirs"].shape[2]
    out = {}
    for k in range(K):
        for s in SIGMAS:
            beta = np.zeros(K)
            beta[k] = s
            out[k, s] = model_vertices_np(md, beta=beta)
    return out


def plot_sweep(path, md, shapes, colors):
    """Grid: two rows (side, top) per PC, one column per sigma in SIGMAS. All panels of
    one view share the same axis limits, so sizes and positions compare directly."""
    K = md["shapedirs"].shape[2]
    evr = 100 * np.asarray(md["explained_variance_ratio"])
    f = md["f"]
    lims = {v: mesh_limits(list(shapes.values()), v) for v in VIEWS}
    nr, nc = 2 * K, len(SIGMAS)
    fig, axes = plt.subplots(nr, nc, figsize=(2.9 * nc + 1.0, 1.15 * nr + 1.3), squeeze=False)
    for k in range(K):
        for vi, view in enumerate(VIEWS):
            r = 2 * k + vi
            for c, s in enumerate(SIGMAS):
                draw_mesh(axes[r, c], shapes[k, s], f, view, vcolors=colors, lims=lims[view])
                if r == 0:
                    axes[r, c].set_title(sigma_label(s), fontsize=10, color=INK)
            head = f"PC{k + 1}  ({evr[k]:.0f} %)\n" if vi == 0 else ""
            axes[r, 0].text(-0.04, 0.5, f"{head}{view}", transform=axes[r, 0].transAxes,
                            ha="right", va="center", fontsize=9, color=INK if vi == 0 else INK2)
    fig.suptitle("principal components from −2σ to +2σ, vertices coloured by template region",
                 fontsize=11, color=INK)
    region_legend(fig, md["region_names"], labels=md["region_labels"])
    fig.subplots_adjust(left=0.09, right=0.995, top=1 - 0.75 / fig.get_figheight(),
                        bottom=0.55 / fig.get_figheight(), wspace=0.03, hspace=0.06)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def displacement(md):
    """(V, K) distance each vertex moves for beta_k = +1, i.e. |shapedirs[v, :, k]|, as a
    percentage of the (normalised) body length."""
    return 100 * np.linalg.norm(np.asarray(md["shapedirs"]), axis=1) / float(md["mean_body_length"])


def plot_displacement(path, md, d, vmax):
    """The mean shape coloured by d[:, k] (one row per PC), one shared colour scale."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    K = d.shape[1]
    evr = 100 * np.asarray(md["explained_variance_ratio"])
    v, f = np.asarray(md["v_template"]), md["f"]
    fig, axes = plt.subplots(K, len(VIEWS), figsize=(4.0 * len(VIEWS) + 1.6, 1.45 * K + 1.0),
                             squeeze=False)
    for k in range(K):
        col = SEQ_CMAP(np.clip(d[:, k] / vmax, 0, 1))[:, :3]
        for c, view in enumerate(VIEWS):
            draw_mesh(axes[k, c], v, f, view, vcolors=col, ambient=0.7)
        axes[k, 0].text(-0.04, 0.5, f"PC{k + 1}\n({evr[k]:.0f} %)", transform=axes[k, 0].transAxes,
                        ha="right", va="center", fontsize=9, color=INK)
    fig.subplots_adjust(left=0.1, right=0.84, top=1 - 0.95 / fig.get_figheight(), bottom=0.05,
                        wspace=0.04, hspace=0.08)
    fig.canvas.draw()  # apply the equal aspect, then put the column titles on one line
    for c, view in enumerate(VIEWS):
        box = axes[0, c].get_position()
        fig.text((box.x0 + box.x1) / 2, 1 - 0.75 / fig.get_figheight(), view, ha="center",
                 va="bottom", fontsize=10, color=INK2)
    cax = fig.add_axes([0.87, 0.15, 0.018, 0.7])
    cb = fig.colorbar(ScalarMappable(Normalize(0, vmax), SEQ_CMAP), cax=cax, extend="max")
    cb.set_label("vertex displacement for +1σ (% of body length)", fontsize=9, color=INK2)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.outline.set_visible(False)
    fig.suptitle("where each principal component changes the fish (on the mean shape)",
                 fontsize=11, color=INK)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_random(path, md, rand_shapes, rand_betas, colors):
    """The mean and the random fish side by side (side and top view, common scale),
    coloured by template region, each titled with its betas."""
    f = md["f"]
    panels = [("mean (β = 0)", np.asarray(md["v_template"]))]
    for i, (v, b) in enumerate(zip(rand_shapes, rand_betas)):
        panels.append((f"r{i}   β = ({', '.join(f'{x:+.1f}' for x in b)})".replace("-", "−"), v))
    lims = {view: mesh_limits([p[1] for p in panels], view) for view in VIEWS}
    nc = len(panels)
    fig, axes = plt.subplots(len(VIEWS), nc, figsize=(3.3 * nc, 1.35 * len(VIEWS) + 1.3), squeeze=False)
    for c, (label, v) in enumerate(panels):
        for r, view in enumerate(VIEWS):
            draw_mesh(axes[r, c], v, f, view, vcolors=colors, lims=lims[view])
        axes[0, c].set_title(label, fontsize=9, color=INK)
    fig.suptitle("generated fish, vertices coloured by the template region they come from",
                 fontsize=11, color=INK)
    region_legend(fig, md["region_names"], labels=md["region_labels"])
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.8 / fig.get_figheight(),
                        bottom=0.5 / fig.get_figheight(), wspace=0.04, hspace=0.04)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    """Draw the four figures and write the region-coloured meshes."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(MODEL_DIR, "fish_model.pkl"))
    ap.add_argument("--n-random", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bands", type=int, default=0, help="axial bands on top of the regions (0 = off)")
    args = ap.parse_args()
    md = load_model(args.model)
    K = md["shapedirs"].shape[2]
    if K == 0:
        raise SystemExit("the model has no shape components (run build_shape_space.py first)")
    out = os.path.join(RESULT_DIR, "pca_viz")
    os.makedirs(out, exist_ok=True)
    f = md["f"]
    colors = region_colors(md, bands=args.bands)

    # random fish: same generator and draw order as demo.py
    rng = np.random.default_rng(args.seed)
    rand_betas = np.array([rng.normal(size=K) for _ in range(args.n_random)]).reshape(-1, K)
    rand_shapes = [model_vertices_np(md, beta=b) for b in rand_betas]

    plot_overview(os.path.join(out, "pca_overview.png"), md, rand_betas)
    shapes = sweep_shapes(md)
    plot_sweep(os.path.join(out, "pc_sweep.png"), md, shapes, colors)
    d = displacement(md)
    vmax = float(max(np.percentile(d[:, k], 99) for k in range(K)))  # robust to fin tips
    plot_displacement(os.path.join(out, "pc_displacement.png"), md, d, vmax)
    plot_random(os.path.join(out, "random_fish.png"), md, rand_shapes, rand_betas, colors)

    write_ply_colors(os.path.join(out, "mean_regions.ply"), md["v_template"], f, colors)
    for k in range(K):
        for s in (-2, 2):
            name = f"pc{k + 1}_{'plus' if s > 0 else 'minus'}2sigma_regions.ply"
            write_ply_colors(os.path.join(out, name), shapes[k, s], f, colors)
        write_ply_colors(os.path.join(out, f"pc{k + 1}_displacement.ply"), md["v_template"], f,
                         SEQ_CMAP(np.clip(d[:, k] / vmax, 0, 1))[:, :3])
    for i, v in enumerate(rand_shapes):
        write_ply_colors(os.path.join(out, f"random_{i}_regions.ply"), v, f, colors)
    viewer = write_viewer(out, md)  # interactive 3D viewer (sliders), data inlined

    evr = np.asarray(md["explained_variance_ratio"])
    print(f"{K} components, explained variance {np.round(100 * evr, 1).tolist()} %")
    for k in range(K):
        top = np.argsort([d[np.asarray(md["region_labels"]) == r, k].mean()
                          for r in range(len(md["region_names"]))])[::-1][:3]
        print(f"  PC{k + 1}: mean displacement per +1 sigma {d[:, k].mean():.2f} % of body length; "
              f"moves most: {', '.join(md['region_names'][r] for r in top)}")
    print("figures and coloured meshes ->", out)
    print("interactive viewer (open in a browser) ->", viewer)


if __name__ == "__main__":
    main()
