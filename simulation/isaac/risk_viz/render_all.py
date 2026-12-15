"""Render one Isaac snapshot per selected scene with the risk overlay (one Isaac process at a time).
Usage: python risk_viz/render_all.py [only_substring]"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import scene_lib as sl  # noqa: E402
import risk_eval as re_  # noqa: E402

PY = os.path.expanduser(r"~\anaconda3\envs\env_isaacsim42\python.exe")
OUT = os.path.join(HERE, "shots")
os.makedirs(OUT, exist_ok=True)

NEAR = "-8,-14,10,6,1,0"
FAR = "-10,-30,24,14,0,0"
JOBS = [  # (key, scene bag, shot cam, sim time offset from the truck epoch or None)
    ("S1a", "cap01a_gallery_vehicles_25m_s00_yaw180_run01", FAR, None),
    ("S1b", "cap01b_gallery_props_18m_s00_yaw180_run01", FAR, None),
    ("S2_01m", "cap02_row_sweep_3p_1_50_s00_x001.0m_run01", NEAR, None),
    ("S2_02m", "cap02_row_sweep_3p_1_50_s01_x002.0m_run01", NEAR, None),
    ("S2_03m", "cap02_row_sweep_3p_1_50_s02_x003.0m_run01", NEAR, None),
    ("S2_05m", "cap02_row_sweep_3p_1_50_s04_x005.0m_run01", NEAR, None),
    ("S2_06m", "cap02_row_sweep_3p_1_50_s05_x006.0m_run01", NEAR, None),
    ("S2_08m", "cap02_row_sweep_3p_1_50_s07_x008.0m_run01", NEAR, None),
    ("S2_10m", "cap02_row_sweep_3p_1_50_s09_x010.0m_run01", NEAR, None),
    ("S7", "cap07_truck_crossing_25m_s00_static_run01", FAR, 13.5),
    ("S10_yaw000", "s10_yaw_sweep_vehicles_s00_yaw000_run01", NEAR, None),
    ("S10_yaw090", "s10_yaw_sweep_vehicles_s02_yaw090_run01", NEAR, None),
]

only = sys.argv[1] if len(sys.argv) > 1 else None
results = {}
rpath = os.path.join(OUT, "results.json")
if os.path.exists(rpath):
    results = json.load(open(rpath, encoding="utf-8"))
for key, bag, cam, toff in JOBS:
    if only and only not in key:
        continue
    sc = sl.load_scene(os.path.join(ROOT, "scenes", bag + ".json"))
    t_s = None
    if toff is not None:
        t_s = next(o["motion"]["epoch_sim_s"] for o in sc["objects"] if o.get("motion")) + toff
    ev = re_.evaluate(sc, t_s)
    ov = dict(t_s=t_s, unk=8.0, objects=[dict(corners_eval=o["corners_eval"], level=o["steady"]) for o in ev["objects"]])
    ovp = os.path.join(OUT, key + "_overlay.json")
    json.dump(ov, open(ovp, "w"))
    png = os.path.join(OUT, key + ".png")
    t = time.time()
    p = subprocess.run([PY, os.path.join(ROOT, "run_isaac.py"), os.path.join(ROOT, "scenes", bag + ".json"),
                        "--snapshot", png, "--shot-cam=" + cam, "--risk-overlay", ovp],
                       cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1", "OMNI_KIT_ACCEPT_EULA": "YES"}, capture_output=True, text=True, encoding="utf-8", errors="replace")
    ok = os.path.exists(png) and os.path.getmtime(png) > t
    print(f"{key}: {'OK' if ok else 'FAIL rc=%d' % p.returncode} {time.time() - t:.0f}s", flush=True)
    if not ok:
        print("\n".join((p.stdout + p.stderr).splitlines()[-25:]), flush=True)
        continue
    ev.pop("objects_corners", None)
    for o in ev["objects"]:
        o.pop("corners_eval", None)
    results[key] = ev
    json.dump(results, open(rpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
