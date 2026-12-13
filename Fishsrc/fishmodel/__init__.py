"""
fishmodel -- a SMAL-like statistical shape model for fish (species shape only).

The model is the shape part of SMAL (Zuffi et al., CVPR 2017) plus an explicit
similarity transform:

    v_shaped = v_template + sum_k beta_k * shapedirs[:, :, k]      (rest shape)
    M        = s * R(rot) @ v_shaped + t                           (placed in the world)

There is no skeleton / skinning / pose yet. The template is the RainbowTrout mesh of
Fishies.blend in its rest pose (data/RainbowTrout_rest.ply, exported together with
its skeleton by blender/export_rest_template.py), so its rig (RainbowTrout_Skeleton)
can be added later on top of the same vertex order. Its bones define the template's
sections (one per bone) and body regions (groups of sections), see template.py.

Package layout
--------------
    _smal.py        re-exports the generic helpers of the SMAL fitting code
                    (Levenberg-Marquardt, closest point on triangles, ...)
    io.py           reading/cleaning the template PLY, writing PLYs, saving models
    template.py     bone sections, body regions, mirror map, mesh graph and the
                    analytic "part scaling" shape basis (partdirs)
    model.py        the shape model M = s R (v_template + B beta) + t
    register.py     surface-only registration of the template to a scan
                    (similarity -> coarse part scaling -> non-rigid ARAP)
    shape_space.py  size normalisation, Procrustes, symmetrisation, PCA
    viz.py          matplotlib previews (no OpenGL needed)

The constants below are absolute paths derived from the location of this file,
so every script works no matter which directory it is started from.
"""
import os

# .../ARK/Fishsrc   (this package lives in .../ARK/Fishsrc/fishmodel)
FISHSRC = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# .../ARK           (project root: contains FishModels/, SMAL/, Fishsrc/)
PROJECT = os.path.abspath(os.path.join(FISHSRC, ".."))
# folder with the exported fish meshes (the scans, incl. the posed RainbowTrout.ply)
PLY_DIR = os.path.join(PROJECT, "FishModels", "PlyModels")
# inputs derived from Fishies.blend (written by blender/export_rest_template.py)
DATA_DIR = os.path.join(FISHSRC, "data")
# the template: RainbowTrout in its REST pose, with per-bone skinning weights.
# (FishModels/PlyModels/RainbowTrout.ply is the same mesh exported in a swim pose:
# bent and asymmetric, so it is not used as the template and not registered as a scan.)
TEMPLATE_NAME = "RainbowTrout"
TEMPLATE_PLY = os.path.join(DATA_DIR, "RainbowTrout_rest.ply")
TEMPLATE_SKELETON = os.path.join(DATA_DIR, "RainbowTrout_skeleton.json")
# the previous template (artist trout `trout_body`, `Fish` rig); now just another scan
BASELINE_PLY = os.path.join(PLY_DIR, "BaselineFish.ply")
# where model pickles are written (fish_template.pkl, fish_model.pkl)
MODEL_DIR = os.path.join(FISHSRC, "models")
# where registrations, previews and evaluation outputs are written
RESULT_DIR = os.path.join(FISHSRC, "results")
