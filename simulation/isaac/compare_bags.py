"""Compare a simulated bag against an original capstone bag.

  python compare_bags.py ORIGINAL_BAG NEW_BAG [--png compare.png]

Checks topic list/types/counts, message layout (PointCloud2 fields, image size, intrinsics),
tf_static poses, and LiDAR points inside each GT box over one full revolution in the middle of
the MEASURING window. Optionally writes a bird's-eye PNG overlay (original grey, new orange).
"""
import argparse
import json

import numpy as np

import rosbag_io as rb
import scene_lib as sl


def measuring_frames(bag):
    gts = (json.loads(rb.read_string(b)) for _, b in bag.messages("/eval/ground_truth"))
    return [g for g in gts if g["measurement_state"] == "MEASURING"]


def reference_stamp(A, B, scene):
    """Camera stamp to compare at. Static scenes: None (each bag's middle MEASURING frame). Scenes with a
    moving object: the MEASURING stamp present in both bags at which that object is closest to y = 0."""
    if not any(g.get("moving") for g in scene["ground_truth"]):
        return None
    fa = {g["camera_stamp_ns"]: g for g in measuring_frames(A)}
    common = set(fa) & {g["camera_stamp_ns"] for g in measuring_frames(B)}
    if not common:
        return None
    mid = next(i for i, g in enumerate(scene["ground_truth"]) if g.get("moving"))
    return min(common, key=lambda t: abs(fa[t]["objects"][mid]["ground_truth"]["y"]))


def mid_sweep(bag, t_ref_ns=None):
    """World-frame points of one revolution (3 sector messages) starting at the LiDAR window of a MEASURING
    frame (the middle one, or the one at camera stamp t_ref_ns), plus that frame's GT message."""
    meas = measuring_frames(bag)
    if t_ref_ns is not None and meas:
        frame = min(meas, key=lambda g: abs(g["camera_stamp_ns"] - t_ref_ns))
    else:
        frame = meas[len(meas) // 2] if meas else None
    stamps = frame["lidar_stamps_ns"] if frame else None
    msgs = [rb.read_pc2(b) for _, b in bag.messages("/point_cloud_A")]
    t0 = min(stamps) * 1e-9 - 1e-4 if stamps else msgs[len(msgs) // 2]["t"] - 1e-4
    start = next((i for i, m in enumerate(msgs) if m["t"] >= t0), len(msgs) // 2)
    per_rev = 1 if msgs[0]["w"] >= 3 * 153600 else 3  # 2nd release: one message per revolution
    sel = msgs[start:start + per_rev]
    tf = sensor_tf(bag, sel[0]["t"])
    R, T = sl.quat_to_mat(tf["OS1_A"]["q_xyzw"]), np.array(tf["OS1_A"]["t"])
    pts = np.concatenate([rb.pc2_xyz(m) for m in sel]).astype(float)
    return pts @ R.T + T, len(sel), frame


def sensor_tf(bag, t_s=None):
    """Sensor poses: /tf_static, or the /tf message nearest to t_s when the crane drives (2nd release S10)."""
    if bag.messages("/tf_static"):
        return {t["child"]: t for t in rb.read_tf(bag.first("/tf_static"))}
    best = None
    for _, b in bag.messages("/tf"):
        r = rb._R(b)
        r.u32()
        ts, _ = r.header()
        if best is None or (t_s is not None and abs(ts - t_s) < best[0]):
            best = (abs(ts - t_s) if t_s is not None else 0, b)
        if t_s is None:
            break
    return {t["child"]: t for t in rb.read_tf(best[1])}


def frame_corners(scene, frame):
    """Box corners per object for a GT frame: per-frame corners for moving objects, else gt.json corners."""
    per = {o["object_id"]: o.get("box_corners_world") for o in (frame or {}).get("objects", [])}
    return [per.get(g["object_id"]) or g["box_corners_world"] for g in scene["ground_truth"]]


def in_box(P, corners, margin=0.02):
    """Points inside a GT box, grown by `margin` metres so hits lying exactly on a face of a
    cuboid proxy are not split by float32 rounding."""
    c = np.asarray(corners, float)
    ctr = c[:4, :2].mean(0)
    poly = c[:4, :2] + margin * (c[:4, :2] - ctr) / np.linalg.norm(c[:4, :2] - ctr, axis=1, keepdims=True) * np.sqrt(2)
    x, y = P[:, 0], P[:, 1]
    ins = np.zeros(len(P), bool)
    j = 3
    for i in range(4):
        xi, yi = poly[i]
        xj, yj = poly[j]
        ins ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi)
        j = i
    return ins & (P[:, 2] >= c[:, 2].min() - 0.05) & (P[:, 2] <= c[:, 2].max() + margin)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original")
    ap.add_argument("new")
    ap.add_argument("--png", help="write a bird's-eye overlay PNG")
    a = ap.parse_args()
    A, B = rb.BagReader(a.original), rb.BagReader(a.new)

    print("== topics (original / new)")
    for name in sorted(set(A.topics) | set(B.topics)):
        ta, tb = A.topics.get(name, (None, "-"))[1], B.topics.get(name, (None, "-"))[1]
        na, nb = len(A.messages(name)), len(B.messages(name))
        flag = "" if ta == tb else "   <-- type differs"
        print(f"  {name:22s} {na:5d} / {nb:5d}  {tb}{flag}")

    print("== message layout")
    pa, pb = rb.read_pc2(A.first("/point_cloud_A")), rb.read_pc2(B.first("/point_cloud_A"))
    print(f"  PointCloud2 fields  {pa['fields']} | {pb['fields']}")
    print(f"  PointCloud2 width   {pa['w']} | {pb['w']}   frame {pa['frame']} | {pb['frame']}")
    ia, ib = rb.read_image(A.first("/rgb")), rb.read_image(B.first("/rgb"))
    print(f"  Image               {ia['w']}x{ia['h']} {ia['enc']} | {ib['w']}x{ib['h']} {ib['enc']}")
    ca, cb = rb.read_caminfo(A.first("/camera_info")), rb.read_caminfo(B.first("/camera_info"))
    print(f"  CameraInfo K max |diff| {np.abs(np.array(ca['K']) - np.array(cb['K'])).max():.2e}")
    tfa, tfb = sensor_tf(A), sensor_tf(B)
    for k in tfa:
        if k in tfb:
            dt = np.abs(np.array(tfa[k]["t"]) - np.array(tfb[k]["t"])).max()
            dq = np.abs(np.array(tfa[k]["q_xyzw"]) - np.array(tfb[k]["q_xyzw"])).max()
            print(f"  tf_static {k:9s} |dt| {dt:.2e} m  |dq| {dq:.2e}")

    scene = json.loads(rb.read_string(A.first("/eval/scene_info")))
    t_ref = reference_stamp(A, B, scene)
    PA, na, fa = mid_sweep(A, t_ref)
    PB, nb, fb = mid_sweep(B, t_ref)
    ca, cbx = frame_corners(scene, fa), frame_corners(scene, fb)
    if t_ref:
        print(f"== moving objects: compared at camera stamp {t_ref * 1e-9:.3f} s (present in both bags)")
    print(f"== LiDAR points in GT boxes, one revolution mid-measurement ({na} / {nb} messages)")
    print(f"  {'object':28s} {'original':>9s} {'new':>9s}")
    for g, c1, c2 in zip(scene["ground_truth"], ca, cbx):
        print(f"  {g['object_id']:28s} {in_box(PA, c1).sum():9d} {in_box(PB, c2).sum():9d}")
    ga, gb = PA[np.abs(PA[:, 2]) < 0.1], PB[np.abs(PB[:, 2]) < 0.1]
    sa = np.linalg.norm(ga[:, :2] - np.array(tfa["OS1_A"]["t"][:2]), axis=1)
    sb = np.linalg.norm(gb[:, :2] - np.array(tfa["OS1_A"]["t"][:2]), axis=1)
    if len(sa) and len(sb):
        q = [5, 25, 50, 75]
        print(f"  ground-hit range percentiles {q}: original {np.percentile(sa, q).round(1)} | new {np.percentile(sb, q).round(1)}")

    if a.png:
        from PIL import Image, ImageDraw
        ef = scene["eval_frame"]
        ev = lambda P: np.stack([ef["dx"] * (P[:, 0] - ef["ox"]), ef["sy"] * (P[:, 1] - ef["oy"])], 1)
        xs = [ev(np.array(c))[:, 0].max() for c in ca]
        ys = [np.abs(ev(np.array(c))[:, 1]).max() for c in ca]
        span = max(max(xs) + 10, 2 * max(ys) + 8)
        S = 1000
        k = S / span
        cx = (max(xs) + 6 - 4) / 2
        tos = lambda E: np.stack([S / 2 - E[:, 1] * k, S / 2 - (E[:, 0] - cx) * k], 1)
        im = Image.new("RGB", (S, S), (250, 250, 250))
        d = ImageDraw.Draw(im)
        for P, col in ((PA, (150, 150, 150)), (PB, (235, 104, 52))):
            e = tos(ev(P[P[:, 2] > 0.15]))
            for x, y in e[(e[:, 0] >= 0) & (e[:, 0] < S) & (e[:, 1] >= 0) & (e[:, 1] < S)][::2]:
                d.point((x, y), fill=col)
        for corners in ca:
            c = tos(ev(np.array(corners)[:4]))
            d.polygon([tuple(p) for p in c], outline=(42, 120, 214))
        d.text((10, 10), "grey: original   orange: new   blue: GT boxes   (points above 0.15 m)", fill=(30, 30, 30))
        im.save(a.png)
        print("wrote", a.png)


if __name__ == "__main__":
    main()
