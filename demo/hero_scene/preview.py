"""Quick geometry preview (not the final look): renders parts with plain
diffuse colours per material under a sun-and-sky, from a few angles,
into one contact sheet.

  PYTHONPATH=~/capstone_rt/pylib /usr/bin/python3 -m hero_scene.preview \
      crane out.png [--angles 0 90 180 270] [--size 480x320] [--spp 24]

module: crane | site | all (crane + site), or a dotted module path with a
build() function returning a list of Parts.
"""
import argparse
import importlib
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.expanduser("~/capstone_rt/pylib"))
import mitsuba as mi  # noqa: E402

mi.set_variant("scalar_rgb")

from hero_scene.geom import flatten, merge  # noqa: E402

PREVIEW_COLORS = {
    "paint_yellow": (0.85, 0.55, 0.04), "paint_white": (0.8, 0.8, 0.8),
    "paint_red_hull": (0.55, 0.08, 0.05), "paint_grey_hull": (0.35, 0.4, 0.45),
    "primer": (0.45, 0.35, 0.28), "steel": (0.5, 0.5, 0.52),
    "steel_dark": (0.15, 0.15, 0.17), "galvanized": (0.6, 0.62, 0.64),
    "rubber": (0.03, 0.03, 0.03), "glass": (0.1, 0.15, 0.2),
    "concrete": (0.45, 0.43, 0.4), "asphalt": (0.12, 0.12, 0.12),
    "rail": (0.4, 0.4, 0.42), "safety_green": (0.3, 0.6, 0.0),
    "safety_stripe": (0.8, 0.7, 0.0), "vest_orange": (0.9, 0.3, 0.02),
    "skin": (0.6, 0.42, 0.32), "cloth_dark": (0.08, 0.09, 0.12),
    "helmet_white": (0.85, 0.85, 0.85), "lamp": (1.0, 0.9, 0.7),
    "rust": (0.35, 0.15, 0.06), "wood": (0.45, 0.3, 0.18),
    "container_blue": (0.1, 0.25, 0.5), "container_red": (0.5, 0.1, 0.07),
}


def load_parts(name):
    if name == "all":
        return load_parts("crane") + load_parts("site")
    if name in ("crane", "site"):
        name = f"hero_scene.{name}"
    mod = importlib.import_module(name)
    return flatten(mod.build())


def write_ply(path, V, F):
    """Binary little-endian PLY (float32 xyz, uint32 triangles)."""
    V = np.ascontiguousarray(V, "<f4")
    tri = np.empty(len(F), [("n", "u1"), ("i", "<u4", 3)])
    tri["n"] = 3
    tri["i"] = F
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 f"element face {len(F)}\nproperty list uchar uint vertex_indices\n"
                 "end_header\n").encode())
        f.write(V.tobytes())
        f.write(tri.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module")
    ap.add_argument("out")
    ap.add_argument("--angles", type=float, nargs="+", default=[-34, 56, 146, 236])
    ap.add_argument("--size", default="480x320")
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--dist", type=float, default=230.0)
    ap.add_argument("--height", type=float, default=45.0)
    ap.add_argument("--target", type=float, nargs=3, default=[0, -10, 34])
    ap.add_argument("--fov", type=float, default=40.0)
    args = ap.parse_args()
    W, H = map(int, args.size.split("x"))
    t0 = time.time()
    parts = load_parts(args.module)
    by = {}
    for p in parts:
        by.setdefault(p.mat, []).append(p)
    scene = {"type": "scene",
             "integrator": {"type": "path", "max_depth": 4},
             "sky": {"type": "sunsky", "sun_direction": [-0.55, -0.45, 0.62]},
             "ground": {"type": "disk",
                        "to_world": mi.ScalarTransform4f().scale([400, 400, 1]),
                        "bsdf": {"type": "diffuse", "reflectance":
                                 {"type": "rgb", "value": [0.3, 0.29, 0.27]}}}}
    ntri = 0
    tmpdir = tempfile.mkdtemp(prefix="hero_prev_")
    for i, (mat, ps) in enumerate(by.items()):
        m = merge(ps, mat, mat)
        ntri += len(m.F)
        path = os.path.join(tmpdir, f"{i}.ply")
        write_ply(path, m.V, m.F)
        col = PREVIEW_COLORS.get(mat, (1.0, 0.0, 1.0))   # magenta: unknown key
        scene[f"m{i}"] = {"type": "ply", "filename": path, "face_normals": True,
                          "bsdf": {"type": "twosided", "bsdf": {
                              "type": "diffuse", "reflectance":
                              {"type": "rgb", "value": col}}}}
    print(f"{len(parts)} parts, {ntri:,} triangles, {len(by)} materials "
          f"({time.time() - t0:.1f} s)")
    tiles = []
    for a in args.angles:
        yaw = math.radians(a)
        tx, ty, tz = args.target
        eye = [tx + math.sin(yaw) * args.dist, ty + math.cos(yaw) * args.dist,
               args.height]
        scene["sensor"] = {"type": "perspective", "fov": args.fov,
                           "to_world": mi.ScalarTransform4f().look_at(
                               origin=eye, target=args.target, up=[0, 0, 1]),
                           "film": {"type": "hdrfilm", "width": W, "height": H},
                           "sampler": {"type": "independent",
                                       "sample_count": args.spp}}
        sc = mi.load_dict(scene)
        img = np.array(mi.render(sc))
        tiles.append(np.clip(img ** (1 / 2.2), 0, 1))
        print(f"angle {a:.0f}: {time.time() - t0:.1f} s")
    shutil.rmtree(tmpdir, ignore_errors=True)
    cols = 2 if len(tiles) > 1 else 1
    rows = math.ceil(len(tiles) / cols)
    sheet = np.zeros((rows * H, cols * W, 3))
    for i, t in enumerate(tiles):
        sheet[(i // cols) * H:(i // cols + 1) * H, (i % cols) * W:(i % cols + 1) * W] = t
    from PIL import Image
    Image.fromarray((sheet * 255).astype(np.uint8)).save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
