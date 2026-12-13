"""
Step 1: build the template model from the rest-pose RainbowTrout.

    python Fishsrc/build_template.py [--ply data/RainbowTrout_rest.ply]
                                     [--skeleton data/RainbowTrout_skeleton.json]
                                     [--name RainbowTrout]

Input (written once by blender/export_rest_template.py from Fishies.blend):
    Fishsrc/data/RainbowTrout_rest.ply       rest-pose mesh, UVs, 43 bone weights
    Fishsrc/data/RainbowTrout_skeleton.json  the 68 bones of RainbowTrout_Skeleton

What it does
------------
1. io.load_baseline: reads the PLY (positions, UVs, bone-weight channels, quads +
   triangles), welds the UV-seam duplicates, splits quads along the shorter
   diagonal and removes degenerate / flap triangles
   -> RainbowTrout: 4512 vertices, 9028 triangles, closed and manifold.
2. template.build_template: mirror map, symmetric weights, one SECTION per weighted
   bone (42 for the RainbowTrout rig), body REGIONS as groups of sections, mesh
   edges, vertex areas and the analytic shape basis `partdirs`.

Writes
------
Fishsrc/models/fish_template.pkl       the template model (no betas yet; partdirs
                                       initialise the registrations)
Fishsrc/models/fish_template.ply       the cleaned template mesh
Fishsrc/models/template_sections.ply   the template coloured by SECTION (one colour per
                                       bone, mirror pairs share a colour); the mesh is
                                       split along section borders so the colours are
                                       crisp in MeshLab / Blender
Fishsrc/models/template_regions.ply    the same, coloured by body REGION
Fishsrc/models/sections/<NN>_<name>.ply  every section as its own mesh (toggle them as
                                       layers in MeshLab)
Fishsrc/models/template_sections.png   side / top / bottom views of the sections, the
                                       skeleton drawn over them, and a colour legend
Fishsrc/models/template_sections.csv   one row per section: region, mirror section,
                                       colour, vertex / triangle count, centroid
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

from fishmodel import MODEL_DIR, TEMPLATE_NAME, TEMPLATE_PLY, TEMPLATE_SKELETON
from fishmodel.io import load_baseline, save_model, split_by_label, write_ply, write_segmented_ply
from fishmodel.template import REGIONS, build_template, label_adjacency, section_of_bone
from fishmodel.viz import (INK2, REGION_COLORS, VIEWS, draw_mesh, hex_color, mesh_limits, plt,
                           region_legend, section_colors, section_legend)


def section_table(md, colors):
    """One dict per section (rows of template_sections.csv)."""
    v, f = md["v_template"], md["f"]
    names, lab, flab = md["section_names"], md["section_labels"], md["section_face_labels"]
    rows = []
    for s, n in enumerate(names):
        sel = lab == s
        c = v[sel].mean(0) if sel.any() else np.full(3, np.nan)
        rows.append({"index": s, "section": n, "region": REGIONS[md["section_regions"][s]],
                     "mirror": names[md["section_mirror"][s]], "color": hex_color(colors[s]),
                     "vertices": int(sel.sum()), "triangles": int((flab == s).sum()),
                     "weight_mass": round(float(md["section_masks"][:, s].sum()), 2),
                     "centroid_x": round(float(c[0]), 4), "centroid_y": round(float(c[1]), 4),
                     "centroid_z": round(float(c[2]), 4)})
    return rows


def sections_png(path, md, colors, views=("side", "top", "bottom")):
    """Sections in 3 views (row 1) and the skeleton drawn over the faded sections
    (row 2: every weighted bone as a line head -> tail in its section's colour), with
    the section legend below."""
    v, f = md["v_template"], md["f"]
    P, T, C = split_by_label(v, f, md["section_face_labels"], colors)  # crisp borders
    names = md["section_names"]
    bones = [b for b in (md.get("skeleton") or {}).get("bones", [])
             if section_of_bone(b["name"]) in names]
    fig, axes = plt.subplots(2, len(views), figsize=(5.2 * len(views), 6.6), squeeze=False)
    for j, view in enumerate(views):
        lims = mesh_limits([v], view)
        draw_mesh(axes[0, j], P, T, view, vcolors=C, lims=lims)
        draw_mesh(axes[1, j], P, T, view, vcolors=0.45 * C + 0.55, lims=lims)  # faded
        a, b, c = VIEWS[view]
        for bone in bones:  # x-ray overlay of the rig
            h, t = np.asarray(bone["head"]), np.asarray(bone["tail"])
            col = colors[names.index(section_of_bone(bone["name"]))] * 0.75
            axes[1, j].plot([h[a], t[a]], [h[b], t[b]], color=col, lw=1.6, solid_capstyle="round")
            axes[1, j].plot(h[a], h[b], "o", ms=2.5, color=col)
        axes[0, j].set_title(f"{view} view", fontsize=10, color=INK2)
    axes[1, 0].set_title("bones of the rig over the sections", fontsize=10, color=INK2, loc="left")
    fig.suptitle(f"{md.get('template_name') or 'template'}: {len(names)} sections, one per bone "
                 f"(mirror pairs share a colour)", fontsize=11)
    section_legend(fig, names, colors, ncol=6)
    fig.tight_layout(rect=(0, 0.2, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def regions_png(path, md, views=("side", "top", "bottom")):
    """The template coloured by body region (groups of sections), 3 views + legend."""
    v, f = md["v_template"], md["f"]
    flab = np.asarray(md["section_regions"])[md["section_face_labels"]]
    P, T, C = split_by_label(v, f, flab, REGION_COLORS)
    fig, axes = plt.subplots(1, len(views), figsize=(5.2 * len(views), 2.9), squeeze=False)
    for j, view in enumerate(views):
        draw_mesh(axes[0, j], P, T, view, vcolors=C, lims=mesh_limits([v], view))
    region_legend(fig, md["region_names"], labels=md["region_labels"])
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    """Build, save and summarise the template model, write the section visualisations."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", default=TEMPLATE_PLY)
    ap.add_argument("--skeleton", default=TEMPLATE_SKELETON)
    ap.add_argument("--name", default=TEMPLATE_NAME)
    args = ap.parse_args()
    os.makedirs(MODEL_DIR, exist_ok=True)
    base = load_baseline(args.ply)  # clean mesh + weights + UVs
    skeleton = None
    if args.skeleton and os.path.exists(args.skeleton):
        with open(args.skeleton) as fh:
            skeleton = json.load(fh)
    md = build_template(base, skeleton=skeleton, name=args.name)  # sections, regions, partdirs, ...
    md["source"] = os.path.basename(args.ply)
    md["source_ply"] = os.path.abspath(args.ply)
    save_model(os.path.join(MODEL_DIR, "fish_template.pkl"), md)
    v, f = md["v_template"], md["f"]
    write_ply(os.path.join(MODEL_DIR, "fish_template.ply"), v, f)

    # ---- sections: one colour per bone section, crisp borders
    # colours: neighbouring sections get the most different colours of the palette
    adj = label_adjacency(md["edges"], md["section_labels"], len(md["section_names"]))
    colors = section_colors(md["section_names"], adj)
    write_segmented_ply(os.path.join(MODEL_DIR, "template_sections.ply"), v, f,
                        md["section_face_labels"], colors)
    region_faces = np.asarray(md["section_regions"])[md["section_face_labels"]]
    write_segmented_ply(os.path.join(MODEL_DIR, "template_regions.ply"), v, f, region_faces, REGION_COLORS)
    sec_dir = os.path.join(MODEL_DIR, "sections")
    os.makedirs(sec_dir, exist_ok=True)
    for old in glob.glob(os.path.join(sec_dir, "*.ply")):  # sections of a previous template
        os.remove(old)
    for s, n in enumerate(md["section_names"]):
        write_segmented_ply(os.path.join(sec_dir, f"{s:02d}_{n}.ply"), v, f,
                            md["section_face_labels"], colors, only=[s])
    rows = section_table(md, colors)
    with open(os.path.join(MODEL_DIR, "template_sections.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    sections_png(os.path.join(MODEL_DIR, "template_sections.png"), md, colors)
    regions_png(os.path.join(MODEL_DIR, "template_regions.png"), md)

    print(f"template {args.name}: {len(base['ply_vertices'])} PLY vertices -> {len(v)} welded, "
          f"{len(f)} triangles, length {md['template_length']:.4f}, mirror-map error {md['sym_error']:.2e}")
    print(f"{len(md['section_names'])} sections (one per weighted bone):")
    for r in rows:
        print(f"   {r['index']:2d} {r['section']:16s} {r['region']:11s} {r['vertices']:5d} vertices "
              f"{r['triangles']:5d} triangles")
    print("regions:", {r: int((md["region_labels"] == i).sum()) for i, r in enumerate(REGIONS)})
    print("partdirs:", md["partdirs"].shape, md["part_names"])
    print("saved", os.path.join(MODEL_DIR, "fish_template.pkl"), "and the section / region "
          "visualisations (template_sections.ply/.png/.csv, template_regions.ply/.png, sections/)")


if __name__ == "__main__":
    main()
