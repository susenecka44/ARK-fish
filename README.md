# ARK: a statistical shape model for fish

This project builds a SMAL-style statistical **shape model of fish** from a handful of 3D fish meshes. One template fish (a rigged rainbow trout) is registered to every scan, so all fish share the same vertices. PCA over these registrations then gives a low-dimensional shape space:

```
v_shaped = v_template + B_S · β          shape blend shapes, β ~ N(0, 1)
M        = s · R(rot) · v_shaped + t      similarity transform (scans come in arbitrary sizes)
```

From β you can generate new plausible fish, interpolate between species, or fit the model to a new mesh. Posture (the trout's rig) is not modelled yet. The template keeps the rig's vertex order, so it can be added later without redoing the registrations.

The method, the registration stages and the model file format are documented in **[Fishsrc/README.md](Fishsrc/README.md)**. This page covers setup, layout and how to run everything.

## Repository layout

```
ARK/
├── Fishsrc/                    the fish shape model (all project code)
│   ├── fishmodel/              library: template, model, registration, PCA, plots, 3D viewer
│   ├── blender/                Blender script that exports the rest-pose template
│   ├── data/                   template mesh + skeleton exported from Blender (input)
│   ├── build_template.py       step 1: build the template and its body sections
│   ├── test_model.py           sanity checks of a template or model
│   ├── register_scans.py       step 2: register the template to every scan
│   ├── build_shape_space.py    step 3: learn the PCA shape space
│   ├── demo.py                 step 4: mean, training and random fish
│   ├── visualize_pca.py        step 5: PCA plots + interactive HTML viewer
│   ├── visualize_parts.py      step 6: plots of the part-scaling fit
│   ├── recover_synthetic.py    optional: synthetic parameter-recovery experiment
│   ├── models/                 generated, not in git
│   └── results/                generated, not in git
├── FishModels/
│   ├── PlyModels/              the input meshes ("scans"), one PLY per fish
│   ├── FbxModels/              rigged FBX exports
│   ├── Fishies.blend           Blender scene with all fish (not in git)
│   └── Sketchfab/              original downloads (not in git)
├── SMAL/                       SMAL model + SMAL fitting code (not in git, required)
├── SMPL_python_v.1.0.0/        SMPL code, used only by the original SMAL demo (not in git)
└── papers/                     reference papers (not in git)
```

## Setup

1. **Python 3.12+** with numpy, scipy, torch and matplotlib:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install numpy scipy torch matplotlib
   ```
2. **SMAL fitting code.** `Fishsrc/fishmodel/_smal.py` imports the generic solvers (Levenberg–Marquardt, closest point on triangles, Umeyama/Kabsch, PLY I/O) from `SMAL/smal_online_V1.0/smal_fit/`. The `SMAL/` folder is not in the repository, so place it at that path before running anything.
3. **Blender 5.0**, optional. It is needed only to re-export the template from `Fishies.blend` (step 0 in [Fishsrc/README.md](Fishsrc/README.md)). The export is already in `Fishsrc/data/`.

## Running the pipeline

Run from the project root (`ARK/`), in this order. A fresh checkout has no `models/` or `results/`, so start at step 1.

```powershell
python Fishsrc\build_template.py           # 1. template + sections        (seconds)
python Fishsrc\test_model.py               #    sanity checks, prints [ok]/[FAIL]
python Fishsrc\register_scans.py           # 2. register all scans         (~2 min per scan)
python Fishsrc\build_shape_space.py --loo  # 3. PCA -> models/fish_model.pkl (--loo: leave-one-out test)
python Fishsrc\demo.py                     # 4. mean / training / random fish
python Fishsrc\visualize_pca.py            # 5. PCA figures + interactive viewer
python Fishsrc\visualize_parts.py          # 6. part-scaling figures
```

`register_scans.py` skips scans that are already registered. Use `--force` to redo them, or pass name filters to register only some scans (`python Fishsrc\register_scans.py DarkChub LakeTrout`).

**Where to look first:**
- `Fishsrc/results/pca_viz/pca_viewer.html`: an interactive 3D viewer with one slider per PC. It opens offline in any browser.
- `Fishsrc/results/<scan>/preview.png`: each registration, with its error map.
- `Fishsrc/results/summary.csv`: registration error for every scan.

## Data

The scans are every `.ply` in `FishModels/PlyModels/` except `RainbowTrout.ply`:

BaselineFish, BullTrout, CrutianCarp, DarkChub, DaseTribilodon, JapanesePencilFish, LakeTrout, RainbowTroutSmall, StripedBass.

`RainbowTrout.ply` is the template trout exported in a swimming pose, so it is bent and asymmetric. The code skips it, and it is excluded from git. The template comes from the rest-pose export `Fishsrc/data/RainbowTrout_rest.ply` instead. The template is also added to the PCA as a training sample.

**To add a fish**, export it as `FishModels/PlyModels/<Name>.ply`, then re-run steps 2–5.

The original CC0 downloads (in `FishModels/Sketchfab/`, not in git) come from this collection: https://sketchfab.com/baxterbaxter/collections/fish-87a21067029145e0b9115baa91e1bb2b

## What is not in git

| Path | Why | How to get it |
|---|---|---|
| `Fishsrc/models/`, `Fishsrc/results/` | generated by the scripts | run the pipeline above |
| `__pycache__/`, `*.pyc` | Python bytecode | created automatically |
| `.venv/`, `venv/` | local environment | see Setup |
| `SMAL/`, `SMPL_python_v.1.0.0/` | third-party, licensed downloads | SMAL: https://smal.is.tue.mpg.de, SMPL: https://smpl.is.tue.mpg.de |
| `*.blend`, `*.blend1` | large Blender scenes and autosaves | kept locally |
| `FishModels/Sketchfab/` | raw downloads | link above |
| `FishModels/PlyModels/RainbowTrout.ply` | not used by the code | — |
| `papers/` | reference PDFs | — |

## Reference

S. Zuffi, A. Kanazawa, D. Jacobs, M. J. Black. *3D Menagerie: Modeling the 3D Shape and Pose of Animals.* CVPR 2017. This is the SMAL model that this project adapts to fish.
