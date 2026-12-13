# Fishsrc: a SMAL-like shape model for fish

This is a statistical **species-shape** model of fish, built the way SMAL builds its model. The template is the **RainbowTrout** mesh of `Fishies.blend` in its rest pose. The rig and pose are deliberately left out for now. The template topology is that of RainbowTrout, so its rig (`RainbowTrout_Skeleton`, stored in the model) can be added later without redoing the registrations.

The bones of that rig define the template's **sections**: one section per weighted bone, 42 in total (head, jaw, eyes, gills, `spine_001–006`, `tail`, the caudal-fin rays `tail_001–005`, and the dorsal, anal, pelvic and pectoral fin rays). The sections are grouped into 8 body **regions**: head, trunk, peduncle, caudal, and the pectoral, pelvic, dorsal and anal fins. The rig has no adipose-fin bone, so that region is empty.

```
v_shaped = v_template + B_S beta          (SMAL: shape blend shapes, beta ~ N(0,1))
M        = s * R(rot) * v_shaped + t       (explicit similarity; scans have arbitrary sizes)
```

| SMAL | here |
|---|---|
| template mesh with skeleton | RainbowTrout in rest pose (`data/RainbowTrout_rest.ply`), welded and triangulated: 4512 vertices, 9028 triangles, closed, mirror-symmetric; 42 bone sections |
| GLoSS (per-part shape) fit to each toy scan | `partdirs`: 15 analytic part-scaling directions (length/height/width per body segment, fin sizes), fitted with similarity by model-based ICP + LM |
| free-form refinement of the registration | ARAP-regularised non-rigid ICP (sparse linear solve per round) |
| PCA over the registered, pose-normalised toys | PCA over the size-normalised, Procrustes-aligned, symmetrised registrations + RainbowTrout |
| `toys_betas` in `smal_CVPR2017_data.pkl` | `train_names`, `train_betas` in `fish_model.pkl` |

The generic building blocks are imported from your SMAL fitting code (`SMAL/smal_online_V1.0/smal_fit`); see `fishmodel/_smal.py`:
- the Levenberg–Marquardt solver
- exact point-to-triangle distance
- normal-compatible nearest neighbours
- Geman–McClure weights
- Umeyama and Kabsch alignment
- PLY reading and writing

## Requirements
- Python 3.13 with torch, numpy, scipy and matplotlib: the same `python` that runs the SMAL fitting code. The `.venv` has no torch.
- Blender 5.0 is needed **only** to re-export the template (step 0). Its output is already in `data/`.

## Run (from `C:\DATA\TUM\ARK`)
**0. Export the template from Blender** (only when the trout changes in `Fishies.blend`). `FishModels/PlyModels/RainbowTrout.ply` was exported while the armature was posed by the `Casual_Swim` action: it is bent and asymmetric, up to 3 cm from the rest mesh. This script switches the armature to its rest pose, without saving the .blend file. It writes `data/RainbowTrout_rest.ply` (positions, UVs, one weight channel per bone) and `data/RainbowTrout_skeleton.json` (the 68 bones: parent, head and tail).
```powershell
& "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" --background FishModels\Fishies.blend --python Fishsrc\blender\export_rest_template.py -- --object RainbowTrout
```

**1. Build and check the template.** Takes a few seconds. Writes:
- `models/fish_template.pkl`
- the section visualisations, below

```powershell
python Fishsrc\build_template.py
```
```powershell
python Fishsrc\test_model.py
```

Section visualisations in `models/`:
- `template_sections.ply`: the template coloured by section, one colour per bone. Mirror pairs share a colour, and neighbouring sections get the most different colours. The mesh is split along section borders, so the colours stay crisp in MeshLab or Blender.
- `template_regions.ply`: the same, coloured by body region.
- `sections/<NN>_<name>.ply`: every section as its own mesh, so you can toggle them as layers in MeshLab.
- `template_sections.png`: side, top and bottom views, the rig's bones drawn over the sections, and the colour legend. `template_regions.png` shows the regions.
- `template_sections.csv`: per section, its region, mirror section, colour, vertex and triangle counts, and centroid.

How the sections are made (`fishmodel/template.py`):
1. A vertex belongs to the bone with its largest weight. The Blender weights are first made mirror-symmetric, because the rig's left and right weights differ by up to 0.28.
2. A triangle belongs to the bone with the largest summed weight over its three corners.
3. A helper bone `<name>_end` counts as its parent bone `<name>`.
4. The region of a vertex is the region of its section.

**2. Register the template to the scans.** Takes about 2 minutes per scan. Scans are all PLYs in `FishModels/PlyModels` except the template itself (`RainbowTrout`); BaselineFish is now one of the scans. Finished scans are skipped; use `--force` to redo one. Registrations made with an earlier template, such as BaselineFish, are detected and redone automatically.
```powershell
python Fishsrc\register_scans.py
```
To register only some scans, pass name filters: `python Fishsrc\register_scans.py CrutianCarp DaseTribilodon`.
Output goes to `results/<scan>/`:
- `preview.png`
- `coarse.ply`
- `registered.ply`
- `registered_rest.ply`
- `registered_error.ply`
- `params.pkl`

Metrics for all scans go to `results/summary.csv`.

**3. Learn the shape space.** Writes `models/fish_model.pkl` plus `results/shape_space/` (the mean, each PC at ±2σ, the reconstructed training fish, and `pcs.png`).
```powershell
python Fishsrc\build_shape_space.py --loo
```
`--loo` additionally fits every scan with a model built *without* it, which measures how well the shape space generalises (`results/shape_space/loo.csv`).

**4. Demo.** Like SMAL's `demo.py`: writes the mean, the training fish and random fish (β ~ N(0,1)) to `results/demo/`. The previews colour every vertex by its template body region.
```powershell
python Fishsrc\demo.py
```

**5. Visualise the PCA.** Takes a few seconds. Every shape has the template's vertex order, so each vertex keeps the colour of its template region (head, trunk, peduncle, caudal, the fins) in every shape. You can see where, for example, the head vertices end up along a PC or in a generated fish.
```powershell
python Fishsrc\visualize_pca.py
```
Output goes to `results/pca_viz/`:

- `pca_overview.png`: explained variance per PC, and the training fish and random fish in β-space with the 1σ/2σ circles.
- `pc_sweep.png`: every PC at −2σ, −1σ, mean, +1σ, +2σ (side and top view, same scale), coloured by region.
- `pc_displacement.png`: the mean coloured by how far each vertex moves for +1σ of each PC (% of body length).
- `random_fish.png`: the mean and random fish coloured by region. These are the same draws as `demo.py`'s `random_<i>`.
- Coloured PLYs for MeshLab or Blender: `mean_regions.ply`, `pc<k>_{minus,plus}2sigma_regions.ply`, `random_<i>_regions.ply`, `pc<k>_displacement.ply`.
- `pca_viewer.html`: an interactive 3D viewer. Open it in a browser; it works offline and needs no server. It has:
  - one slider per PC (−3σ…+3σ) and a "Sweep" animation;
  - the training fish as presets, plus random fish;
  - a draggable β-plane;
  - colouring by region, region + bands, or displacement from the mean;
  - region isolation: click a region in the legend to show only it, e.g. only the head.

  The page template is `fishmodel/pca_viewer.html`, and `fishmodel/viewer.py` inlines the model into it. `fish_pca.json` holds the same data for hosting the template next to it.

`--bands 24` additionally shades alternating slices along the template's body axis. This shows correspondence finer than the regions: a stretched band means that slice of the body got longer.

**6. Visualise the 15 parts of the registration (S1).** Takes about 20 seconds. Name filters work as in step 2; `--no-scan` skips reading the scan PLYs.
```powershell
python Fishsrc\visualize_parts.py
```
Output goes to `results/parts_viz/`:
- `parts_basis.png`: each of the 15 parts alone at −30 %, 0 and +30 %, coloured by where it stretches the fish.
- `parts_alpha.png` / `parts_alpha.csv`: the fitted alpha of every scan for every part (blue = smaller than the trout, red = bigger).
- `<scan>_parts.png`: the scan's 15 alpha values as bars, and scan → template → + part scaling (S1) → + ARAP (S2), in the canonical frame and coloured by region.
- `<scan>_parts_only.ply`: the template with only the part scaling applied, region colours.

**Optional: synthetic parameter recovery** (the fish counterpart of the SMAL experiment), with an optional pose-like tail bend:
```powershell
python Fishsrc\recover_synthetic.py --n 3 --bend
```

## Registration stages (`fishmodel/register.py`)
1. **S0 similarity:** 24 PCA-axis hypotheses, each refined by trimmed similarity ICP on area-uniform samples of the template body (fins excluded). The best distinct hypotheses are kept.
2. **S1 coarse shape:** LM inside the ICP loop on `[alpha, rotation, translation, log scale]`, freeing the shape directions step by step while the robust scale σ and the priors are annealed. The 4 best S0 hypotheses go through S1a, and the 2 best of those through all of S1; the best by surface Chamfer wins.
3. **S2 non-rigid:** ARAP-ICP on the free vertex positions. Each round has a local step (per-vertex rotations by SVD) and a global step (one sparse linear solve), with point-to-plane + point-to-point data terms in both directions. The ARAP weight λ goes 10 → 0.3.
4. **Canonical shape:** `registered_rest = Rᵀ (Y − t) / s`, which is the input to the PCA.

## Model file (`models/fish_model.pkl`, plain pickle of numpy arrays)
- `v_template` (V,3): the mean shape
- `f` (F,3)
- `shapedirs` (V,3,K)
- `shape_sigma`
- `explained_variance_ratio`
- `train_names`
- `train_betas` (N,K)
- `train_shapes`
- `partdirs`, `part_names`
- `region_names`, `region_labels`, `region_masks`
- `section_names`, `section_labels` (per vertex), `section_face_labels`, `section_masks`, `section_regions`, `section_mirror`
- `bone_names`, `weights` (symmetrised), `weights_blender` (as painted in Blender), `skeleton` (bones of `RainbowTrout_Skeleton`)
- `fin_mask`
- `sym_vertex_map`
- `edges`
- `vertex_area`
- `vt`, `ft` (UVs, OBJ-style)
- `mean_body_length`

Load it with `fishmodel.io.load_model`. Evaluate it with `fishmodel.model.FishShapeModel` (torch) or `model_vertices_np` (numpy).

Frame: x = body axis (head at −x), y = left/right (sagittal plane y = 0), z = dorsal (+z).

## Notes and limitations
- **Posture is not modelled yet.** A bent tail, an open mouth or folded fins in a scan end up in the registration, and therefore in the shape space. Adding the rig would separate posture from shape.
- **Fins the template lacks cannot be modelled.** The RainbowTrout mesh has no adipose fin, so a scan's adipose fin (e.g. BaselineFish's) is left unexplained by the registration. Conversely, a template fin that a species lacks is flattened onto the body.
- **The number of components is at most N−1.** With N training fish (scans + the template) there are at most N−1 components. The ±2σ meshes extrapolate beyond the training fish.
- **`alpha` and the scale `s` are partly redundant.** Uniform length/height/width scaling looks like a size change. This does not affect the shape space, which removes size explicitly.



TODO:
visualize the KNN, ARAP in detail - visualize the pca, icp?