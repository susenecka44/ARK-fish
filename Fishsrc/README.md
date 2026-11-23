# Fishsrc: a SMAL-like shape model for fish

This is a statistical **species-shape** model of fish, built the way SMAL builds its model, with BaselineFish.ply as the template. The rig and pose are deliberately left out for now. The template topology is that of BaselineFish, so its rig (the `Fish` armature in `Fishies.blend`) can be added later without redoing the registrations.

```
v_shaped = v_template + B_S beta          (SMAL: shape blend shapes, beta ~ N(0,1))
M        = s * R(rot) * v_shaped + t       (explicit similarity; scans have arbitrary sizes)
```

| SMAL | here |
|---|---|
| template mesh with skeleton | BaselineFish.ply, welded and triangulated: 6407 vertices, 12794 triangles, closed, mirror-symmetric |
| GLoSS (per-part shape) fit to each toy scan | `partdirs`: 16 analytic part-scaling directions (length/height/width per body segment, fin sizes), fitted with similarity by model-based ICP + LM |
| free-form refinement of the registration | ARAP-regularised non-rigid ICP (sparse linear solve per round) |
| PCA over the registered, pose-normalised toys | PCA over the size-normalised, Procrustes-aligned, symmetrised registrations + BaselineFish |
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
- Blender is **not** needed.

## Run (from `C:\DATA\TUM\ARK`)
**1. Build and check the template.** Takes a few seconds. Writes `models/fish_template.pkl` and `models/template_regions.ply` (vertices coloured by body region).
```powershell
python Fishsrc\build_template.py
```
```powershell
python Fishsrc\test_model.py
```

**2. Register the template to the scans.** Takes about 2 minutes per scan. Finished scans are skipped; use `--force` to redo one.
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

**4. Demo.** Like SMAL's `demo.py`: writes the mean, the training fish and random fish (β ~ N(0,1)) to `results/demo/`.
```powershell
python Fishsrc\demo.py
```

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
- **Fins absent in a species collapse onto the body.** Example: cyprinids such as the dark chub have no adipose fin, so the template's adipose fin flattens onto the body there.
- **The number of components is at most N−1.** With 4 scans + baseline that is at most 4 components. The ±2σ meshes extrapolate beyond the training fish.
- **`alpha` and the scale `s` are partly redundant.** Uniform length/height/width scaling looks like a size change. This does not affect the shape space, which removes size explicitly.
