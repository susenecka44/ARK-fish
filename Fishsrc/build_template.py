"""
Step 1: build the template model from BaselineFish.ply.

    python Fishsrc/build_template.py

Writes Fishsrc/models/fish_template.pkl (v_template = welded BaselineFish, no betas yet,
partdirs = analytic part-scaling basis used to initialise the registrations) and
Fishsrc/models/template_regions.ply (vertices coloured by body region, for checking).
"""
import os

import numpy as np

from fishmodel import BASELINE_PLY, MODEL_DIR
from fishmodel.io import load_baseline, save_model, write_ply, write_ply_colors
from fishmodel.template import REGIONS, build_template

REGION_COLORS = np.array([
    [0.85, 0.85, 0.85],  # head
    [0.30, 0.55, 0.90],  # trunk
    [0.20, 0.75, 0.75],  # peduncle
    [0.95, 0.60, 0.10],  # caudal
    [0.90, 0.20, 0.20],  # pec
    [0.60, 0.20, 0.80],  # pelvic
    [0.20, 0.70, 0.20],  # dorsal
    [0.90, 0.85, 0.10],  # anal
    [0.55, 0.35, 0.15],  # adipose
])


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    base = load_baseline(BASELINE_PLY)
    md = build_template(base)
    md["source"] = os.path.basename(BASELINE_PLY)
    save_model(os.path.join(MODEL_DIR, "fish_template.pkl"), md)
    write_ply(os.path.join(MODEL_DIR, "fish_template.ply"), md["v_template"], md["f"])
    write_ply_colors(os.path.join(MODEL_DIR, "template_regions.ply"), md["v_template"], md["f"],
                     REGION_COLORS[md["region_labels"]])
    v = md["v_template"]
    print(f"template: {len(base['ply_vertices'])} PLY vertices -> {len(v)} welded, {len(md['f'])} triangles")
    print(f"length {md['template_length']:.4f}, mirror-map error {md['sym_error']:.2e}")
    print("regions:", {r: int((md["region_labels"] == i).sum()) for i, r in enumerate(REGIONS)})
    print("partdirs:", md["partdirs"].shape, md["part_names"])
    print("saved", os.path.join(MODEL_DIR, "fish_template.pkl"))


if __name__ == "__main__":
    main()
