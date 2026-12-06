#!/usr/bin/env python3
"""1 s system recorder (no root): CPU, temperatures, throttling, GPU, memory
and CPU per process, one line per second written straight to disk.

Why: the NUC reset itself during a demo run on 2026-12-07 01:07 and nothing
was left on disk about the state just before (no kernel log for team1, the
window log was in memory only). The demo window (demo/crane_demo.py) starts
this with the window and stops it when the window closes; files go to
~/capstone_rt/demo_logs/ (the window keeps the newest sessions only).
Load-check origin: ~/capstone_rt/load_check_20261207/sysrec.py.

Usage: sysrec.py OUT.jsonl [ALERT_FILE] [--crit-margin 10]
Every second one JSON line (flushed + fsync):
  t, cpu_pct (all cores), cpu_core_pct[], freq_mhz[] (scaling_cur_freq),
  temp_c{coretemp labels, x86_pkg, acpitz...}, temp_max,
  throttle{core, package} (sums of thermal_throttle counters, all CPUs),
  gpu{gt0_mhz, gt1_mhz, gt0_busy_pct, gt1_busy_pct} (1 - rc6 residency),
  mem{used_mb, avail_mb, swap_used_mb},
  procs{name: cpu_pct} for team1 processes (one core = 100 %),
  proc_gpu{name: render_ms_per_s} from /proc/<pid>/fdinfo drm-engine-*.
Not readable as team1: RAPL energy (root only), other users' processes
(/proc hidepid=invisible), perf counters (perf_event_paranoid 4).

Alert rule (writes ALERT_FILE when given; the load checks stopped on it,
the demo window only keeps it):
  max core temperature >= coretemp critical - margin (110 - 10 = 100 C),
  or thermal throttle counters (core + package, all CPUs) rising by more
  than THROTTLE_RATE in 10 s.
"""
import glob
import json
import os
import signal
import sys
import time

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))

pos = [a for a in sys.argv[1:] if not a.startswith("--")
       and a != (sys.argv[sys.argv.index("--crit-margin") + 1]
                 if "--crit-margin" in sys.argv else None)]
OUT = pos[0]
ALERT = pos[1] if len(pos) > 1 else None
MARGIN = float(sys.argv[sys.argv.index("--crit-margin") + 1]) if "--crit-margin" in sys.argv else 10.0
THROTTLE_RATE = 50          # counter increase per 10 s that counts as "fast"
HZ = os.sysconf("SC_CLK_TCK")
UID = os.getuid()


def rd(path, cast=int):
    try:
        with open(path) as f:
            return cast(f.read().strip())
    except (OSError, ValueError):
        return None


def coretemp_dir():
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        if rd(h + "/name", str) == "coretemp":
            return h
    return None


CT = coretemp_dir()
CRIT = (rd(CT + "/temp1_crit") or 100000) / 1000 if CT else 100.0
LIMIT = CRIT - MARGIN if CT else 90.0


def cpu_times():
    out = []
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu"):
                v = list(map(int, line.split()[1:]))
                idle = v[3] + v[4]
                out.append((sum(v), idle))
    return out   # [all, cpu0, cpu1, ...]


def name_of(pid):
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
    except OSError:
        return None
    cmd = [c.decode(errors="replace") for c in cmd if c]
    if not cmd:
        return None
    exe = os.path.basename(cmd[0])
    joined = " ".join(cmd)
    for c in cmd[1:3]:
        if c.endswith(".py"):
            return os.path.basename(c)[:-3]          # node / script name
    if exe.startswith("python") and "ros2" in joined:
        if " bag play" in joined or "bag play" in joined:
            return "ros2_bag_play"
        if " launch " in joined:
            return "ros2_launch"
        if "daemon" in joined:
            return "ros2_daemon"
    if "chrome-remote-desktop-host" in joined:
        return "crd_host"
    if exe == "Xvfb":
        return "Xvfb" + (cmd[1] if len(cmd) > 1 else "")
    return exe


def proc_stats():
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            st = os.stat(f"/proc/{d}")
            if st.st_uid != UID:
                continue
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
            fields = s[s.rindex(")") + 2:].split()
            ticks = int(fields[11]) + int(fields[12])
        except (OSError, ValueError):
            continue
        out[int(d)] = ticks
    return out


def gpu_ns(pid):
    """sum of drm-engine-* ns over the pid's DRM clients (unique client id)."""
    seen, total = set(), 0
    try:
        fds = os.listdir(f"/proc/{pid}/fdinfo")
    except OSError:
        return None
    for fd in fds:
        try:
            txt = open(f"/proc/{pid}/fdinfo/{fd}").read()
        except OSError:
            continue
        if "drm-driver" not in txt:
            continue
        cid = None
        eng = 0
        for line in txt.splitlines():
            if line.startswith("drm-client-id:"):
                cid = line.split()[1]
            elif line.startswith("drm-engine-") and line.endswith("ns"):
                eng += int(line.split()[1])
        if cid in seen:
            continue
        seen.add(cid)
        total += eng
    return total if seen else None


def temps():
    t = {}
    if CT:
        for f in glob.glob(CT + "/temp*_input"):
            label = rd(f.replace("_input", "_label"), str) or os.path.basename(f)
            v = rd(f)
            if v is not None:
                t[label] = v / 1000
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        typ = rd(z + "/type", str)
        v = rd(z + "/temp")
        if typ and v is not None and v > 0:
            t.setdefault("zone_" + typ, v / 1000)
    return t


def throttle():
    core = pkg = 0
    for c in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/thermal_throttle"):
        core += rd(c + "/core_throttle_count") or 0
        pkg += rd(c + "/package_throttle_count") or 0
    return {"core": core, "package": pkg}


def gpu():
    g = {}
    for gt in ("gt0", "gt1"):
        base = f"/sys/class/drm/card0/gt/{gt}"
        g[gt + "_mhz"] = rd(base + "/rps_act_freq_mhz")
        g[gt + "_rc6_ms"] = rd(base + "/rc6_residency_ms")
    return g


def mem():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            m[k] = int(v.split()[0]) // 1024
    return {"used_mb": m["MemTotal"] - m["MemAvailable"], "avail_mb": m["MemAvailable"],
            "swap_used_mb": m["SwapTotal"] - m["SwapFree"]}


prev_cpu, prev_p, prev_t = cpu_times(), proc_stats(), time.monotonic()
prev_g = gpu()
prev_gpu = {}
names = {}
thr_hist = []
fd = os.open(OUT, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
while True:
    time.sleep(1.0)
    now = time.monotonic(); dt = now - prev_t
    cur_cpu = cpu_times()
    pct = [round(100 * (1 - (c[1] - p[1]) / max(c[0] - p[0], 1)), 1) for c, p in zip(cur_cpu, prev_cpu)]
    cur_p = proc_stats()
    procs = {}
    proc_gpu = {}
    for pid, ticks in cur_p.items():
        if pid not in names:
            names[pid] = name_of(pid)
        n = names[pid]
        if n is None:
            continue
        d = ticks - prev_p.get(pid, ticks)
        procs[n] = round(procs.get(n, 0) + 100 * d / HZ / dt, 1)
        g = gpu_ns(pid)
        if g is not None:
            if pid in prev_gpu:
                proc_gpu[n] = round(proc_gpu.get(n, 0) + (g - prev_gpu[pid]) / 1e6 / dt, 1)
            prev_gpu[pid] = g
    procs = {k: v for k, v in sorted(procs.items(), key=lambda x: -x[1]) if v > 0.5}
    g = gpu()
    gout = {"gt0_mhz": g["gt0_mhz"], "gt1_mhz": g["gt1_mhz"]}
    for gt in ("gt0", "gt1"):
        a, b = g[gt + "_rc6_ms"], prev_g[gt + "_rc6_ms"]
        if a is not None and b is not None:
            gout[gt + "_busy_pct"] = round(max(0.0, 100 * (1 - (a - b) / (1000 * dt))), 1)
    t = temps()
    tmax = max((v for k, v in t.items() if not k.startswith("zone_iwlwifi")), default=None)
    thr = throttle()
    thr_hist.append((now, thr["core"] + thr["package"]))
    thr_hist = [x for x in thr_hist if now - x[0] <= 10.5]
    thr10 = thr_hist[-1][1] - thr_hist[0][1]
    rec = {"t": round(time.time(), 3), "cpu_pct": pct[0], "cpu_core_pct": pct[1:],
           "freq_mhz": [ (rd(f) or 0) // 1000 for f in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"), key=lambda s: int(s.split("/cpu")[2].split("/")[0]))],
           "temp_c": t, "temp_max": tmax, "throttle": thr, "throttle_10s": thr10,
           "gpu": gout, "mem": mem(), "procs": procs, "proc_gpu": proc_gpu}
    reason = None
    if tmax is not None and tmax >= LIMIT:
        reason = f"temp {tmax} >= {LIMIT}"
    elif thr10 > THROTTLE_RATE:
        reason = f"throttle +{thr10} in 10 s"
    if reason:
        rec["alert"] = reason
    if reason and ALERT:
        with open(ALERT, "a") as f:
            f.write(f"{rec['t']} {reason}\n"); f.flush(); os.fsync(f.fileno())
    os.write(fd, (json.dumps(rec) + "\n").encode()); os.fsync(fd)
    prev_cpu, prev_p, prev_t, prev_g = cur_cpu, cur_p, now, g
