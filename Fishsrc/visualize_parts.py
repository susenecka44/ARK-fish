"""
Visualise the 15 body parts that the registration scales in its coarse stage (S1),
and how much every registered scan used each of them.

    python Fishsrc/visualize_parts.py [scan name filters ...] [--amount 0.3] [--no-scan]

The 15 "parts" are the columns of partdirs (template.build_partdirs). Each one is a
smooth deformation of the template, scaled by its coefficient alpha_k:
    len_<segment>     (4)  head, trunk, peduncle, caudal get longer
    height_<segment>  (4)  head, trunk, peduncle, caudal get higher (about the midline)
    width_<segment>   (3)  head, trunk, peduncle get wider
    size_<fin>        (4)  pectoral, pelvic, dorsal, anal fin grow away from their base
alpha_k = 0.1 means "10 % longer / higher / wider / bigger" for that part. In S1 the
registration fits these 15 numbers (plus rotation, translation and scale) to the scan,
then S2 (ARAP) adds the free-form detail the 15 parts cannot express.

Writes to Fishsrc/results/parts_viz/:
    parts_basis.png        one row per part: the template with only that part at
                           -amount, 0 and +amount, coloured by where the part stretches
                           the mesh (grey = untouched, dark blue = stretched most)
    parts_alpha.png        all registered scans x 15 parts: the fitted alpha
                           (blue = smaller than the trout, red = bigger)
    parts_alpha.csv        the same numbers as a table
    <scan>_parts.png       one scan: its 15 alpha values as bars, and
                           scan | template | + part scaling (S1) | + ARAP (S2)
                           in the canonical frame, vertices coloured by template region
    <scan>_parts_only.ply  template + part scaling (S1), region colours (MeshLab / Blender)

Uses the template model (models/fish_template.pkl): its partdirs are the ones the
registrations were fitted with.
"""
import argparse
import csv
import glob
import os
import pickle

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from fishmodel import MODEL_DIR, PLY_DIR, RESULT_DIR
from fishmodel._smal import sample_surface
from fishmodel.io import load_model, read_mesh, write_ply_colors
from fishmodel.viz import (INK, INK2, draw_mesh, draw_points, mesh_limits, plt, region_colors,
                           region_legend)

OUT = os.path.join(RESULT_DIR, "parts_viz")

KIND = {"len": "length", "height": "height", "width": "width", "size": "fin size"}
PART = {"pec_fin": "pectoral", "pelv_fin": "pelvic", "dorsal_fin": "dorsal", "anal_fin": "anal"}
# view in which each kind of part is easiest to see
VIEW_OF = {"len": "side", "height": "side", "width": "top", "size_pec_fin": "top",
           "size_pelv_fin": "bottom", "size_dorsal_fin": "side", "size_anal_fin": "side"}

# "where does this part act": neutral grey (untouched) -> blue (stretched most)
STRETCH_CMAP = LinearSegmentedColormap.from_list("stretch", [
    "#e4e4e1", "#b7d3f6", "#6da7ec", "#2a78d6", "#184f95"])
# alpha: blue = smaller than the template, grey = same, red = bigger
DIV_CMAP = LinearSegmentedColormap.from_list("div", [
    "#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f5aaa9", "#e34948", "#a32f2e"])
NEG_HEX, POS_HEX = "#2a78d6", "#e34948"
SCAN_RGB = (0.62, 0.62, 0.6)


def split_name(name):
    """'len_head' -> ('length', 'head');  'size_pec_fin' -> ('fin size', 'pectoral')."""
    kind, part = name.split("_", 1)
    return KIND[kind], PART.get(part, part)


def view_of(name):
    """View that shows the part best (side for length and height, top for width, ...)."""
    return VIEW_OF[name] if name in VIEW_OF else VIEW_OF[name.split("_", 1)[0]]


def stretch(md, k):
    """(V,) where part k deforms the template, in [0, 1].

    For every edge (i, j):  r_ij = |B_i - B_j| / |v_i - v_j|,  the change of the edge
    vector per unit alpha relative to its length. A vertex gets the largest r of its
    edges; normalised by the 98th percentile. A pure shift (e.g. the tail moving back
    when the trunk gets longer) changes no edge, so it stays grey: the colour shows
    where the part STRETCHES the mesh, not everything that moves."""
    v, E = np.asarray(md["v_template"]), np.asarray(md["edges"])
    B = np.asarray(md["partdirs"])[:, :, k]
    r = np.linalg.norm(B[E[:, 0]] - B[E[:, 1]], axis=1) / np.linalg.norm(v[E[:, 0]] - v[E[:, 1]], axis=1)
    s = np.zeros(len(v))
    np.maximum.at(s, E[:, 0], r)
    np.maximum.at(s, E[:, 1], r)
    return np.clip(s / max(np.quantile(s, 0.98), 1e-12), 0, 1)


def plot_basis(path, md, amount):
    """One row per part: template + c * partdirs[:, :, k] for c in (-amount, 0, +amount),
    in the view that shows that part best, coloured by stretch(). All panels of one view
    share their axis limits, so sizes compare directly."""
    v, f = np.asarray(md["v_template"]), md["f"]
    B, names = np.asarray(md["partdirs"]), list(md["part_names"])
    cs = (-amount, 0.0, amount)
    shapes = {(k, c): v + c * B[:, :, k] for k in range(len(names)) for c in cs}
    lims = {}
    for view in set(view_of(n) for n in names):
        lims[view] = mesh_limits([shapes[k, c] for k, n in enumerate(names) for c in cs
                                  if view_of(n) == view], view)
    nr, nc = len(names), len(cs)
    fig, axes = plt.subplots(nr, nc, figsize=(3.0 * nc + 1.6, 1.05 * nr + 1.4), squeeze=False)
    for k, name in enumerate(names):
        col = STRETCH_CMAP(stretch(md, k))[:, :3]
        view = view_of(name)
        for c, a in enumerate(cs):
            draw_mesh(axes[k, c], shapes[k, a], f, view, vcolors=col, lims=lims[view], ambient=0.6)
            if k == 0:
                axes[k, c].set_title("template" if a == 0 else f"{a:+.0%}".replace("-", "−"),
                                     fontsize=10, color=INK)
        kind, part = split_name(name)
        axes[k, 0].text(-0.04, 0.5, f"{kind}: {part}\n", transform=axes[k, 0].transAxes,
                        ha="right", va="center", fontsize=9, color=INK)
        axes[k, 0].text(-0.04, 0.5, f"\n{view} view", transform=axes[k, 0].transAxes,
                        ha="right", va="center", fontsize=8, color=INK2)
    fig.suptitle("the 15 parts the registration scales (S1), each alone\n"
                 "colour: where that part stretches the fish (grey = untouched)",
                 fontsize=11, color=INK)
    fig.subplots_adjust(left=0.2, right=0.99, top=1 - 1.0 / fig.get_figheight(),
                        bottom=0.2 / fig.get_figheight(), wspace=0.03, hspace=0.08)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def registered_scans(md, filters):
    """[(name, fit)] of every results/<name>/params.pkl made with the current template
    (same name and vertex count), optionally filtered by name substrings."""
    out = []
    for p in sorted(glob.glob(os.path.join(RESULT_DIR, "*", "params.pkl"))):
        name = os.path.basename(os.path.dirname(p))
        if filters and not any(q.lower() in name.lower() for q in filters):
            continue
        with open(p, "rb") as fh:
            fit = pickle.load(fh)
        reg = fit.get("registered")
        if (fit.get("basis", "partdirs") == "partdirs" and fit.get("template") == md.get("template_name")
                and reg is not None and len(reg) == len(md["v_template"])):
            out.append((name, fit))
    return out


def plot_alpha_table(path, md, fits):
    """Heat map: one row per scan, one column per part, colour = alpha (diverging,
    symmetric around 0). Cells with |alpha| >= 10 % carry their value."""
    names = list(md["part_names"])
    A = np.array([np.asarray(fit["alpha"]) for _, fit in fits])
    vmax = max(0.1, np.ceil(np.abs(A).max() * 20) / 20)  # next 5 %
    fig, ax = plt.subplots(figsize=(0.62 * len(names) + 2.6, 0.42 * len(fits) + 2.2))
    ax.pcolormesh(A, cmap=DIV_CMAP, vmin=-vmax, vmax=vmax, edgecolors="white", linewidth=2)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if abs(A[i, j]) >= 0.1:
                ax.text(j + 0.5, i + 0.5, f"{A[i, j]:+.0%}".replace("-", "−"), ha="center",
                        va="center", fontsize=7, color="white" if abs(A[i, j]) > 0.6 * vmax else INK)
    ax.set_yticks(np.arange(len(fits)) + 0.5, [n for n, _ in fits])
    ax.set_xticks(np.arange(len(names)) + 0.5, [split_name(n)[1] for n in names], rotation=90)
    ax.invert_yaxis()
    # group headers (length / height / width / fin size) above the columns
    kinds = [split_name(n)[0] for n in names]
    for kind in dict.fromkeys(kinds):
        js = [j for j, q in enumerate(kinds) if q == kind]
        ax.text((js[0] + js[-1] + 1) / 2, -0.35, kind, ha="center", va="bottom", fontsize=9, color=INK)
        if js[0] > 0:
            ax.axvline(js[0], color="white", lw=6)
    ax.tick_params(length=0, colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=DIV_CMAP, norm=plt.Normalize(-vmax, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("alpha  (−: smaller than the trout, +: bigger)", fontsize=8, color=INK2)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.0%}".replace("-", "−")))
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_title("how much each scan scales each part (S1 alpha)", fontsize=11, color=INK, pad=24)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def write_alpha_csv(path, md, fits):
    """parts_alpha.csv: one row per scan, one column per part, plus the S1 scale."""
    names = list(md["part_names"])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scan", "scale"] + names)
        for n, fit in fits:
            w.writerow([n, f"{fit['scale']:.4f}"] + [f"{a:.4f}" for a in np.asarray(fit["alpha"])])


def scan_rest(name, fit, n=200000):
    """The scan's surface samples (P, N) moved into the canonical (template) frame by
    undoing the fitted similarity:  P_rest = R^T (P - t) / s,  N_rest = R^T N.
    None if the scan PLY is missing."""
    path = os.path.join(PLY_DIR, name + ".ply")
    if not os.path.exists(path):
        return None
    V, F = read_mesh(path)
    P, N, _ = sample_surface(V, F, n, seed=0)
    R, t, s = np.asarray(fit["R"]), np.asarray(fit["trans"]), float(fit["scale"])
    return (P - t) @ R / s, N @ R


def plot_scan(path, md, name, fit, scan):
    """Left: the scan's 15 alpha values as horizontal bars. Right: scan | template |
    template + part scaling (S1) | registered (S2), side and top view, canonical frame,
    common scale, vertices coloured by template region."""
    v, f = np.asarray(md["v_template"]), md["f"]
    B, names = np.asarray(md["partdirs"]), list(md["part_names"])
    alpha = np.asarray(fit["alpha"])
    parts_only = v + B @ alpha  # == fit["coarse_rest"]: S1 without the similarity
    colors = region_colors(md)
    panels = [("template (RainbowTrout)", v), ("+ part scaling (S1)", parts_only),
              ("+ ARAP (S2) = registered", np.asarray(fit["registered_rest"]))]
    if scan is not None:
        panels.insert(0, ("scan", None))
    views = ("side", "top")
    meshes = [m for _, m in panels if m is not None] + ([scan[0]] if scan is not None else [])
    lims = {vw: mesh_limits(meshes, vw) for vw in views}

    fig = plt.figure(figsize=(4.6 + 3.3 * len(panels), 5.2))
    gs = fig.add_gridspec(2, 1 + len(panels), width_ratios=[1.45] + [1] * len(panels),
                          left=0.075, right=0.995, top=0.86, bottom=0.12, wspace=0.05, hspace=0.05)
    # --- bars
    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(names))
    ax.barh(y, 100 * alpha, height=0.62, color=[POS_HEX if a >= 0 else NEG_HEX for a in alpha])
    lim = 100 * max(0.1, np.abs(alpha).max()) * 1.35
    for i, a in enumerate(alpha):
        txt = "0 %" if round(100 * a) == 0 else f"{100 * a:+.0f} %".replace("-", "−")
        ax.text(100 * a + (1 if a >= 0 else -1) * 0.02 * lim, i, txt,
                ha="left" if a >= 0 else "right", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [" ".join(split_name(n)) for n in names])
    ax.invert_yaxis()
    ax.set_xlim(-lim, lim)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_xlabel("alpha (%)  − smaller   + bigger than the trout", fontsize=8, color=INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color="#e7e7e7", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.set_title("S1 part scaling", fontsize=10, color=INK)
    # --- meshes
    for j, (label, m) in enumerate(panels):
        for i, vw in enumerate(views):
            a = fig.add_subplot(gs[i, 1 + j])
            if m is None:
                draw_points(a, scan[0], scan[1], vw, rgb=SCAN_RGB, s=0.25)
                a.set_xlim(*lims[vw][0])
                a.set_ylim(*lims[vw][1])
            else:
                draw_mesh(a, m, f, vw, vcolors=colors, lims=lims[vw])
            if i == 0:
                a.set_title(label, fontsize=10, color=INK)
    m = fit["metrics"]
    fig.suptitle(f"{name}: S1 chamfer {fit['coarse_metrics']['chamfer_rel']:.2%} → "
                 f"S2 chamfer {m['chamfer_rel']:.2%} of body length   (canonical frame: "
                 f"pose and size of the fit undone)", fontsize=11, color=INK)
    region_legend(fig, md["region_names"], labels=md["region_labels"], bbox_to_anchor=(0.6, 0.0))
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def main():
    """Basis figure, alpha table over all scans, then one figure (+ PLY) per scan."""
    ap = argparse.ArgumentParser()
    ap.add_argument("filters", nargs="*", help="only scans whose name contains one of these")
    ap.add_argument("--amount", type=float, default=0.3, help="alpha shown in parts_basis.png")
    ap.add_argument("--no-scan", action="store_true", help="do not read the scan PLYs (faster)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    md = load_model(os.path.join(MODEL_DIR, "fish_template.pkl"))
    plot_basis(os.path.join(OUT, "parts_basis.png"), md, args.amount)
    print("parts_basis.png")
    fits = registered_scans(md, args.filters)
    if not fits:
        print("no registrations of the current template found: run register_scans.py first")
        return
    plot_alpha_table(os.path.join(OUT, "parts_alpha.png"), md, fits)
    write_alpha_csv(os.path.join(OUT, "parts_alpha.csv"), md, fits)
    print("parts_alpha.png, parts_alpha.csv")
    colors = region_colors(md)
    B = np.asarray(md["partdirs"])
    for name, fit in fits:
        scan = None if args.no_scan else scan_rest(name, fit)
        plot_scan(os.path.join(OUT, f"{name}_parts.png"), md, name, fit, scan)
        write_ply_colors(os.path.join(OUT, f"{name}_parts_only.ply"),
                         np.asarray(md["v_template"]) + B @ np.asarray(fit["alpha"]), md["f"], colors)
        print(f"{name}_parts.png, {name}_parts_only.ply")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
