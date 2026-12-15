"""Build Isaac Sim scene files (scenes/<bag>.json) from the capstone ROSbag release.

  python make_scenes.py --tar rosbag_20261009.tar --out scenes
  python make_scenes.py --rig-bag path/to/bag_dir --gt a/gt.json b/gt.json --out scenes

The sensor rig (LiDAR/camera pose, intrinsics, scan layout) is measured from one bag and shared
by every scene; objects come from each bag's gt.json.
"""
import argparse
import json
import os
import shutil
import tarfile
import tempfile

import scene_lib as sl


def from_tar(tar_path):
    gts, rig = [], None
    with tarfile.open(tar_path, "r:") as t:
        for m in t:
            if m.isfile() and m.name.endswith("/gt.json"):
                gts.append(json.load(t.extractfile(m)))
            elif rig is None and m.isfile() and m.name.endswith(".db3"):
                tmp = tempfile.mkdtemp(prefix="capstone_rig_")
                db = os.path.join(tmp, "bag_0.db3")
                with t.extractfile(m) as src, open(db, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 24)
                rig = sl.rig_from_bag(db)
                shutil.rmtree(tmp, ignore_errors=True)
    return gts, rig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar", help="capstone ROSbag tar (reads gt.json files and one bag for the rig)")
    ap.add_argument("--rig-bag", help="bag directory or .db3 to measure the sensor rig from")
    ap.add_argument("--gt", nargs="*", default=[], help="gt.json files")
    ap.add_argument("--out", default="scenes")
    a = ap.parse_args()

    if a.tar:
        gts, rig = from_tar(a.tar)
    else:
        gts = [json.load(open(p, encoding="utf-8")) for p in a.gt]
        rig = sl.rig_from_bag(a.rig_bag)
    if rig is None or not gts:
        raise SystemExit("no rig bag or no gt.json found")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "rig.json"), "w", encoding="utf-8") as f:
        json.dump(rig, f, indent=1)
    for gt in gts:
        sc = sl.scene_from_gt(gt, rig)
        with open(os.path.join(a.out, gt["bag_name"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(sc, f, indent=1)
        sizes = ", ".join(f'{o["object_class"]} {o["proxy"]["size"][0]:.1f}x{o["proxy"]["size"][1]:.1f}x{o["proxy"]["size"][2]:.1f}'
                          for o in sc["objects"][:3])
        print(f'{gt["bag_name"]}: {len(sc["objects"])} objects ({sizes}{", ..." if len(sc["objects"]) > 3 else ""})')
    print(f"wrote {len(gts)} scenes + rig.json to {a.out}")


if __name__ == "__main__":
    main()
