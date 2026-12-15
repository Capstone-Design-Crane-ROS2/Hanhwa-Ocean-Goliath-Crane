"""Record every 2nd-release scene with Isaac and compare each bag with its original."""
import glob, os, subprocess, sys, time
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.expanduser(r"~\anaconda3\envs\env_isaacsim42\python.exe")
SRC = _BAGS_2ND
env = {**os.environ, "PYTHONUTF8": "1", "OMNI_KIT_ACCEPT_EULA": "YES"}
keys = sys.argv[1:] or ["01", "02", "03", "04", "06", "07", "08", "09", "10", "12"]
os.makedirs(os.path.join(ROOT, "out", "compare_b2"), exist_ok=True)
for k in keys:
    sc = glob.glob(os.path.join(ROOT, "scenes", f"capstone_b2_{k}_*.json"))[0]
    bag = os.path.basename(sc)[:-5]
    out = os.path.join(ROOT, "out", bag + "_isaac")
    t = time.time()
    r = subprocess.run([PY, os.path.join(ROOT, "run_isaac.py"), sc], env=env, cwd=ROOT,
                       stdout=open(out + ".log", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
    orig = glob.glob(os.path.join(SRC, "*", bag, "bag"))[0]
    c = subprocess.run([sys.executable, os.path.join(ROOT, "compare_bags.py"), orig, out, "--png",
                        os.path.join(ROOT, "out", "compare_b2", bag + ".png")], env=env, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    open(os.path.join(ROOT, "out", "compare_b2", bag + ".txt"), "w", encoding="utf-8").write(c.stdout + c.stderr)
    print(k, bag, "record exit", r.returncode, f"{time.time() - t:.0f}s", "compare exit", c.returncode, flush=True)
