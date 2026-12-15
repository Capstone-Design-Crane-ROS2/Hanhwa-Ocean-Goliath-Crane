"""The viewer and a recording do not fit in the GPU together (10 GB): wait for the viewer to exit, record, reopen the viewer.

  python record_then_view.py <viewer pid> <recorder python> <run_isaac.py> <scene.json> [viewer flags...]
"""
import os
import subprocess
import sys
import time

pid, py, script, scene = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
flags = sys.argv[5:]
env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUTF8": "1"}


def alive(p):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {p}", "/NH"], capture_output=True, text=True, errors="replace").stdout
    return str(p) in out


while alive(pid):
    time.sleep(1)
time.sleep(3)  # let the GPU memory come back
print("recording", scene, flush=True)
code = subprocess.run([py, script, scene], env=env).returncode
print("recording exit", code, flush=True)
subprocess.Popen([py, script, scene] + flags, env=env, stdout=sys.stdout, stderr=subprocess.STDOUT)
print("viewer reopened", flush=True)
