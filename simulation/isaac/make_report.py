"""Collect original vs Isaac results into one JSON for the comparison page.

  python make_report.py --tar %USERPROFILE%\\Downloads\\rosbag_20261009.tar --out out\\report.json

For every out/<bag>_isaac bag: the middle MEASURING camera frame of both bags (960x540 JPEG),
one LiDAR revolution of both bags in the eval frame (subsampled, int16 cm), GT boxes, per-object
points-in-box counts and topic counts. Writes <out>/index.json (one light row per bag) and
<out>/bags/<bag>.json (images and clouds), so the page loads one bag at a time.
"""
import argparse
import base64
import glob
import io
import json
import os
import shutil
import tempfile

import numpy as np
from PIL import Image

import compare_bags as cb
import rosbag_io as rb
from run_all import data_index, extract_db3, tar_index

HERE = os.path.dirname(os.path.abspath(__file__))


def mid_frame_jpeg(bag, frame=None):
    """Camera frame of the given GT frame (or the middle MEASURING frame) as a 960x540 JPEG data URI."""
    if frame is None:
        meas = cb.measuring_frames(bag)
        frame = meas[len(meas) // 2] if meas else None
    want = frame["camera_stamp_ns"] if frame else None
    imgs = bag.messages("/rgb")
    best = None
    for _, b in imgs:
        m = rb.read_image(b)
        d = abs(m["t"] * 1e9 - want) if want else 0
        if best is None or d < best[0]:
            best = (d, m)
        if want is None:
            break
    m = best[1]
    a = np.frombuffer(m["data"], np.uint8).reshape(m["h"], m["w"], 3)
    buf = io.BytesIO()
    Image.fromarray(a).resize((960, 540)).save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def cloud_b64(P, scene, n_max=30000, seed=0):
    ef = scene["eval_frame"]
    E = np.stack([ef["dx"] * (P[:, 0] - ef["ox"]), ef["sy"] * (P[:, 1] - ef["oy"]), P[:, 2]], 1)
    m = (E[:, 0] > -8) & (E[:, 0] < 50) & (np.abs(E[:, 1]) < 40) & (E[:, 2] < 14)
    E = E[m]
    if len(E) > n_max:
        E = E[np.random.default_rng(seed).choice(len(E), n_max, replace=False)]
    return base64.b64encode(np.round(E * 100).astype("<i2").tobytes()).decode(), int(m.sum())


def counts(bag):
    return {name: len(bag.messages(name)) for name in sorted(bag.topics)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar")
    ap.add_argument("--data", help="unpacked release folder, instead of --tar")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "report"))
    a = ap.parse_args()
    idx = data_index(a.data) if a.data else tar_index(a.tar)
    summary = {}
    sp = os.path.join(HERE, "out", "summary.json")
    if os.path.exists(sp):
        summary = json.load(open(sp, encoding="utf-8"))
    rows = []
    for d in sorted(glob.glob(os.path.join(HERE, "out", "*_isaac"))):
        bag_name = os.path.basename(d)[:-6]
        if not os.path.exists(os.path.join(d, "metadata.yaml")) or bag_name not in idx:
            continue
        print("report:", bag_name, flush=True)
        tmp = tempfile.mkdtemp(prefix="capstone_rep_")
        try:
            A, B = rb.BagReader(idx[bag_name] if a.data else extract_db3(a.tar, idx[bag_name], tmp)), rb.BagReader(d)
            scene = json.loads(rb.read_string(A.first("/eval/scene_info")))
            t_ref = cb.reference_stamp(A, B, scene)  # moving objects: a stamp present in both bags
            PA, _, fa = cb.mid_sweep(A, t_ref)
            PB, _, fb = cb.mid_sweep(B, t_ref)
            corners_a, corners_b = cb.frame_corners(scene, fa), cb.frame_corners(scene, fb)
            ca, na = cloud_b64(PA, scene)
            cbb, nb = cloud_b64(PB, scene)
            ef = scene["eval_frame"]
            boxes = []
            for g, c, c2 in zip(scene["ground_truth"], corners_a, corners_b):
                c, c2 = np.array(c), np.array(c2)
                boxes.append(dict(id=g["object_id"], cls=g["object_class"], sup=g["super_label"],
                                  pos=g["eval_position"], yaw=g["eval_yaw_deg"],
                                  corners=np.round(np.stack([ef["dx"] * (c[:, 0] - ef["ox"]), ef["sy"] * (c[:, 1] - ef["oy"]), c[:, 2]], 1), 3).tolist(),
                                  moving=bool(g.get("moving")), n_orig=int(cb.in_box(PA, c).sum()), n_isaac=int(cb.in_box(PB, c2).sum())))
            pa, pb = rb.read_pc2(A.first("/point_cloud_A")), rb.read_pc2(B.first("/point_cloud_A"))
            row = dict(
                bag=bag_name, case=scene["case_name"], stage=scene["ground_truth"][0]["stage_label"] if scene["ground_truth"] else "",
                n_objects=len(boxes), rev_orig=len(PA), rev_isaac=len(PB),
                in_box_orig=sum(x["n_orig"] for x in boxes), in_box_isaac=sum(x["n_isaac"] for x in boxes),
                topics_orig=counts(A), topics_isaac=counts(B), width_orig=pa["w"], width_isaac=pb["w"],
                isaac_seconds=summary.get(bag_name, {}).get("seconds"),
                dynamic=any(x["moving"] for x in boxes),
                n_meas_orig=len(cb.measuring_frames(A)), n_meas_isaac=len(cb.measuring_frames(B)))
            rows.append(row)
            heavy = dict(row, img_orig=mid_frame_jpeg(A, fa), img_isaac=mid_frame_jpeg(B, fb),
                         frame_stamp=(fa or {}).get("camera_stamp_ns"), pts_orig=ca, pts_isaac=cbb,
                         n_roi_orig=na, n_roi_isaac=nb, boxes=boxes)
            os.makedirs(os.path.join(a.out, "bags"), exist_ok=True)
            with open(os.path.join(a.out, "bags", bag_name + ".json"), "w", encoding="utf-8") as f:
                json.dump(heavy, f, separators=(",", ":"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows), f, separators=(",", ":"))
    print("wrote", a.out, len(rows), "bags")


if __name__ == "__main__":
    main()
