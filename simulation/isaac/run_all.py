"""Record every scene with Isaac Sim 4.2 and compare each result with its original bag.

  python run_all.py --tar %USERPROFILE%\\Downloads\\rosbag_20261009.tar
  python run_all.py --tar ... --only cap02 --skip-existing

Steps per bag: build scenes/<bag>.json (make_scenes), run run_isaac.py in its own Isaac process,
pull the original bag_0.db3 out of the tar into a temp folder, run compare_bags.py (text + PNG),
then delete the temp copy. Results: out/<bag>_isaac/, out/compare/<bag>.txt|.png, out/summary.json.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ISAAC_PY = os.path.expanduser(r"~\anaconda3\envs\env_isaacsim42\python.exe")


def tar_index(tar_path):
    """bag_name -> TarInfo of its bag_0.db3"""
    idx = {}
    with tarfile.open(tar_path, "r:") as t:
        for m in t:
            if m.isfile() and m.name.endswith("/bag/bag_0.db3"):
                idx[m.name.split("/")[-3]] = m
    return idx


def data_index(root):
    """bag_name -> <bag>/bag folder of an already unpacked release (read in place, the folder is read-only by contract)."""
    return {os.path.basename(os.path.dirname(p)): p for p in glob.glob(os.path.join(root, "*", "*", "bag"))}


def extract_db3(tar_path, member, dst_dir):
    with tarfile.open(tar_path, "r:") as t, t.extractfile(member) as src, \
            open(os.path.join(dst_dir, "bag_0.db3"), "wb") as f:
        shutil.copyfileobj(src, f, 1 << 24)
    return dst_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar", help="original ROSbag tar (scene source and comparison reference)")
    ap.add_argument("--data", help="unpacked release folder, instead of --tar (uses the existing scenes/)")
    ap.add_argument("--scenes", default=os.path.join(HERE, "scenes"))
    ap.add_argument("--only", default="", help="substring filter on bag names")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--isaac-python", default=DEFAULT_ISAAC_PY if os.path.exists(DEFAULT_ISAAC_PY) else sys.executable)
    ap.add_argument("--extra", default="", help="extra arguments for run_isaac.py, e.g. \"--frames 3 --stabilize 2\"")
    a = ap.parse_args()

    if a.tar:
        subprocess.run([sys.executable, os.path.join(HERE, "make_scenes.py"), "--tar", a.tar, "--out", a.scenes], check=True)
    scenes = sorted(p for p in glob.glob(os.path.join(a.scenes, "*.json")) if not p.endswith("rig.json") and a.only in p)
    idx = data_index(a.data) if a.data else tar_index(a.tar) if a.tar else {}
    out_root = os.path.join(HERE, "out")
    cmp_dir = os.path.join(out_root, "compare")
    os.makedirs(cmp_dir, exist_ok=True)
    summary_path = os.path.join(out_root, "summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {}

    for k, sc in enumerate(scenes):
        bag = os.path.basename(sc)[:-5]
        out_bag = os.path.join(out_root, bag + "_isaac")
        print(f"\n=== [{k + 1}/{len(scenes)}] {bag}", flush=True)
        if a.skip_existing and os.path.exists(os.path.join(out_bag, "metadata.yaml")):
            print("    exists, skipped")
            continue
        t0 = time.time()
        log_path = os.path.join(out_root, bag + "_isaac.log")
        with open(log_path, "w", encoding="utf-8") as log:
            r = subprocess.run([a.isaac_python, os.path.join(HERE, "run_isaac.py"), sc, "--out", out_bag] + a.extra.split(),
                               stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUTF8": "1"})
        entry = dict(isaac_exit=r.returncode, seconds=round(time.time() - t0, 1), log=log_path)
        print(f"    isaac exit {r.returncode} in {entry['seconds']} s (log {log_path})", flush=True)
        if r.returncode == 0 and bag in idx:
            tmp = idx[bag] if a.data else tempfile.mkdtemp(prefix="capstone_orig_")
            try:
                if not a.data:
                    extract_db3(a.tar, idx[bag], tmp)
                res = subprocess.run([sys.executable, os.path.join(HERE, "compare_bags.py"), tmp, out_bag,
                                      "--png", os.path.join(cmp_dir, bag + ".png")], capture_output=True, text=True)
                with open(os.path.join(cmp_dir, bag + ".txt"), "w", encoding="utf-8") as f:
                    f.write(res.stdout + res.stderr)
                entry["compare"] = os.path.join(cmp_dir, bag + ".txt")
                print("    compared ->", entry["compare"], flush=True)
            finally:
                if not a.data:
                    shutil.rmtree(tmp, ignore_errors=True)
        summary[bag] = entry
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
    print("\nsummary:", summary_path)


if __name__ == "__main__":
    main()
