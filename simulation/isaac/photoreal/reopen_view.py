"""Open the viewer for a scenario of the other site once the current viewer has exited (the GPU holds one Isaac).

  python reopen_view.py <viewer pid> <python> <run_isaac.py> <scene.json> [viewer flags...]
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
time.sleep(3)
subprocess.Popen([py, script, scene] + flags, env=env)
