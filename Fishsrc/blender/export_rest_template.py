"""
Export a rigged fish mesh from Fishies.blend in its REST pose (run inside Blender).

    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" --background ^
        FishModels/Fishies.blend --python Fishsrc/blender/export_rest_template.py ^
        -- [--object RainbowTrout] [--out Fishsrc/data]

Why
---
The PLYs exported from the scene are taken in the CURRENT pose of the armature. The
RainbowTrout_Skeleton is posed by the `Casual_Swim` action, so RainbowTrout.ply is a
bent, asymmetric fish (up to 3 cm away from the rest mesh). A template must be the
neutral, straight, mirror-symmetric rest pose, so this script switches the armature
to REST before reading the mesh.

Writes (to --out, default Fishsrc/data)
---------------------------------------
<object>_rest.ply       binary PLY in the same layout as Blender's own export:
                        vertex properties  x y z  s t  (UV)  + one float per vertex
                        group (the skinning weight of every bone); vertices are split
                        where the UV coordinates differ (UV seams); faces are the
                        original polygons (quads / triangles). World coordinates.
<object>_skeleton.json  the armature: for every bone its name, parent, head and tail
                        (world coordinates, rest pose), whether it deforms and whether
                        the mesh has a vertex group for it, plus the armature name.

Nothing in the .blend file is changed or saved (the pose switch is in memory only).
"""
import json
import os
import sys

import bpy
import numpy as np


def parse_args():
    """Arguments after the '--' separator of the Blender command line."""
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    here = os.path.dirname(os.path.abspath(__file__))
    args = {"object": "RainbowTrout", "out": os.path.join(here, "..", "data")}
    for i, a in enumerate(argv):
        if a in ("--object", "--out") and i + 1 < len(argv):
            args[a[2:]] = argv[i + 1]
    return args


def rest_mesh(ob):
    """World-space vertex positions of `ob` with its armature in REST position.

    The armature modifier is evaluated with pose_position = 'REST', i.e. every bone at
    its rest transform, which leaves the bind-pose mesh unchanged. Returns
    (V, 3) positions and the evaluated mesh (caller must call to_mesh_clear)."""
    arms = [m.object for m in ob.modifiers if m.type == "ARMATURE" and m.object is not None]
    if not arms and ob.parent is not None and ob.parent.type == "ARMATURE":
        arms = [ob.parent]
    for arm in arms:
        arm.data.pose_position = "REST"
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    assert len(me.vertices) == len(ob.data.vertices), "a modifier changed the topology"
    co = np.empty(3 * len(me.vertices))
    me.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], ev, me, (arms[0] if arms else None)


def vertex_weights(ob):
    """(V, G) skinning weights of the original mesh, columns in vertex-group order."""
    W = np.zeros((len(ob.data.vertices), len(ob.vertex_groups)))
    for v in ob.data.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    return W, [g.name for g in ob.vertex_groups]


def write_ply(path, P, UV, W, names, polys):
    """Binary little-endian PLY: float x y z s t <weights...>, face list uchar uint."""
    props = ["x", "y", "z", "s", "t"] + names
    header = ["ply", "format binary_little_endian 1.0", "comment rest pose, export_rest_template.py",
              f"element vertex {len(P)}"] + [f"property float {p}" for p in props] + \
             [f"element face {len(polys)}", "property list uchar uint vertex_indices", "end_header"]
    data = np.concatenate([P, UV, W], 1).astype("<f4")
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(data.tobytes())
        for poly in polys:
            fh.write(np.uint8(len(poly)).tobytes())
            fh.write(np.asarray(poly, dtype="<u4").tobytes())


def main():
    args = parse_args()
    out = os.path.abspath(args["out"])
    os.makedirs(out, exist_ok=True)
    ob = bpy.data.objects[args["object"]]
    pos, ev, me, arm = rest_mesh(ob)
    W, groups = vertex_weights(ob)
    # ---- split vertices along UV seams: one PLY vertex per (mesh vertex, UV) pair
    uvl = me.uv_layers.active.data if me.uv_layers.active else None
    key_to_idx, P, UV, WW, polys = {}, [], [], [], []
    for poly in me.polygons:
        idx = []
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            uv = tuple(uvl[li].uv) if uvl is not None else (0.0, 0.0)
            key = (vi, round(uv[0], 6), round(uv[1], 6))
            if key not in key_to_idx:
                key_to_idx[key] = len(P)
                P.append(pos[vi])
                UV.append(uv)
                WW.append(W[vi])
            idx.append(key_to_idx[key])
        polys.append(idx)
    ply_path = os.path.join(out, f"{ob.name}_rest.ply")
    write_ply(ply_path, np.array(P), np.array(UV), np.array(WW), groups, polys)
    # ---- skeleton (rest pose, world coordinates)
    bones = []
    if arm is not None:
        M = arm.matrix_world
        for b in arm.data.bones:
            bones.append({"name": b.name, "parent": b.parent.name if b.parent else None,
                          "head": list(M @ b.head_local), "tail": list(M @ b.tail_local),
                          "deform": bool(b.use_deform), "has_group": b.name in groups})
    skel_path = os.path.join(out, f"{ob.name}_skeleton.json")
    with open(skel_path, "w") as fh:
        json.dump({"object": ob.name, "armature": arm.name if arm else None,
                   "vertex_groups": groups, "bones": bones}, fh, indent=1)
    orig = np.array([v.co[:] for v in ob.data.vertices]) @ np.array(ob.matrix_world)[:3, :3].T \
        + np.array(ob.matrix_world)[:3, 3]
    print(f"[export] {ob.name}: {len(ob.data.vertices)} vertices ({len(P)} after UV split), "
          f"{len(polys)} faces, {len(groups)} vertex groups, {len(bones)} bones; "
          f"rest vs bind max diff {np.abs(pos - orig).max():.2e}")
    print(f"[export] wrote {ply_path}\n[export] wrote {skel_path}")
    ev.to_mesh_clear()


main()
