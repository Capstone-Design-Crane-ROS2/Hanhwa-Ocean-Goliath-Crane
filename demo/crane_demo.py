#!/usr/bin/env python3
"""골리앗 크레인 상황인식 시연 실행 창 (system python3 + PyQt5 + rclpy).

Open it with demo/crane_demo.sh (sources ROS 2 Humble, ROS_DOMAIN_ID 11):

    ~/Hanhwa-Ocean-Goliath-Crane-fusion/demo/crane_demo.sh

User flow: choose a scene (or "다른 bag 폴더 열기…") -> 시작 -> 정지.

시작:
  1. checks that no other program publishes the system's topics in this
     ROS domain (two systems on one domain mix their data);
  2. reads the whole bag once ("준비 중", progress): the USB disk gives
     ~50 MB/s cold, the simulation bags need 130-250 MB/s at the real-time
     rate, so a cold bag drops frames (same warm read as every run script);
  3. starts launch/crane_safety.launch.py (the normal launch file; nothing
     here changes how it runs by hand) with the dataset's params file,
     camera + fusion + overlay (simulation) and RViz with a per-run copy of
     config/rviz/crane_demo.rviz laid out for the screen;
  4. shows /risk/state (level, object, distance, time to collision) and the
     playback position (risk state stamp within the bag's LiDAR stamps);
  5. the player gets -d 2 (waits 2 s after creating its publishers, also at
     each loop restart), and demo/start_check.py warns in the status line
     and the log when the start of the bag was still lost or the TF was
     missing at the start ("..., 다시 시작을 권함").
  6. simulation with fusion: the fusion node waits up to 0.75 s (node
     default 0.5 s) for the second half of a frame, and the overlay runs
     with stabilize:=true (fusion/overlay_hold.py: held boxes, timeout keeps
     the previous image, "준비 중" for the first 2 s). Only this window
     passes them (fusion_overrides / overlay_overrides launch arguments);
     a hand-run ros2 launch keeps the defaults.
Logs: ~/capstone_rt/demo_logs/<session>_window.log (window log and status
  changes, each line written to disk at once) and <session>_sysrec.jsonl
  (demo/sysrec.py: CPU, temperatures, throttling, CPU per process, every
  second, from opening to closing the window; "시스템 상태 기록" in 고급
  설정 turns it off). The newest LOG_KEEP_SESSIONS sessions are kept.
정지 / closing the window: SIGINT to ros2 launch (= Ctrl-C, every node
  stops itself), SIGTERM then SIGKILL to the process group if it hangs,
  then a check that nothing of the group is left.

The dataset (1차 / 2차 simulation, 실측) follows from the bag; the "데이터"
box overrides it. 실측 runs LiDAR only (camera, fusion and overlay off),
with the topic remaps and world TF of tools/run_real_bags.sh.

Test hooks (not needed for the demo): --test-script FILE runs the steps in
the JSON file (select / start / wait / shot / stop / close), --test-report
FILE writes what happened in each run; --log-file FILE copies the log.
"""

import argparse
import ctypes
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

import yaml
from PyQt5.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMainWindow, QPlainTextEdit, QProgressBar, QPushButton,
    QScrollArea, QToolButton, QVBoxLayout, QWidget)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "fusion"))
from start_check import StartCheck  # noqa: E402
from risk_band import caption  # noqa: E402

RUNTIME = REPO / "demo" / "runtime"        # per-run RViz copy (gitignored)
RVIZ_TEMPLATE = REPO / "config" / "rviz" / "crane_demo.rviz"
IMAGE_DOCK = "카메라 영상 + 위험 단계"     # Image display name in the template
CAMERA_PYTHON = Path.home() / "venv_camera" / "bin" / "python"
DATA = Path("/srv/capstone_data")
D1 = DATA / "캡스톤디자인2_ROSbag_20261009"
D2 = DATA / "캡스톤디자인2_ROSbag_2차_20261122"
DR = DATA / "캡스톤디자인2_ROSbag_실측_20261119"
LOOP_DEFAULT_BELOW_S = 10.0   # bags shorter than this (real time) loop
# ros2 bag play -d: the player sleeps this long after creating its
# publishers, before the first message (Humble rosbag2_transport player.cpp:
# publishers in the constructor, sleep in play(); also before each loop).
# Gives DDS discovery time: once in ~17 runs the first 1.5 s of scans were
# lost without it (real near-pass bag, 2026-12-06; demo/start_check.py).
PLAY_DELAY_S = 2.0
# loop restart: the player's delay plus the restart gap; stale_input shown
# only after this
LOOP_GAP_HIDE_S = PLAY_DELAY_S + 2.0
STOP_SIGINT_WAIT_S = 25.0     # then SIGTERM to the group
STOP_SIGTERM_WAIT_S = 8.0     # then SIGKILL
# Fusion wait for the other half of a frame (node default 0.5 s): the LiDAR
# path (merge -> objects) of the demo set-up reached p95 0.42 s, max 0.50 s
# (truck crossing on the remote screen, 2026-12-07), so 0.5 s turned late
# frames into camera_only ones. Demo window only.
FUSION_MAX_WAIT_S = 0.75
DEMO_LOGS = Path.home() / "capstone_rt" / "demo_logs"
LOG_KEEP_SESSIONS = 30        # newest window sessions kept in DEMO_LOGS
SYSREC = REPO / "demo" / "sysrec.py"


@dataclass
class Dataset:
    key: str
    label: str
    params: str
    real: bool = False


DATASETS = {
    "1차": Dataset("1차", "1차 시뮬레이션", "config/system/dataset_20261009.yaml"),
    "2차": Dataset("2차", "2차 시뮬레이션", "config/system/dataset_20261122.yaml"),
    "실측": Dataset("실측", "실측 (11/19)", "config/system/real_20261119.yaml",
                  real=True),
}
# Real recording: same values as tools/run_real_bags.sh (scans and
# tf_static only, Livox topic remap, world TF from the README ground plane).
REAL_LAUNCH_ARGS = [
    "bag_topics:=/livox/points /tf_static",
    "bag_remaps:=/livox/points:=/point_cloud_A "
    "/camera/camera/color/image_raw:=/rgb",
    "static_tf:=-0.035717 0.021043 2.846782 0.018209 0.24351 -0.023934 "
    "0.969432 world camera_link",
    "bag_play_args:=--wait-for-all-acked 2000",
]


@dataclass
class DemoBag:
    title: str        # list name: scene and level
    note: str         # second line
    path: Path


# Order = demo flow. Levels in the names are the recorded runs (11/26 at
# the real-time rate, 12/06 at rate 1.0); 실측 is the 12/06 demo run.
DEMO_BAGS = [
    DemoBag("트럭 횡단 (정상 · 퓨전 인식)", "트럭이 크레인 앞 25 m를 가로지름",
            D1 / "S7_트럭횡단" / "cap07_truck_crossing_25m_s00_static_run01"),
    DemoBag("대형 차량 4종 (정상 · 차종 인식)", "버스, 소방차, 미니버스, 구급차",
            D2 / "S06_클래스갤러리_대형차량4종"
            / "capstone_b2_07_large_vehicle_gallery_s00_yaw180_run01"),
    DemoBag("지게차 다가옴 (정상 → 주의)", "지게차가 크레인 쪽으로 다가옴",
            D2 / "S09_지게차_다가옴"
            / "capstone_b2_10_forklift_approach_s00_static_run01"),
    DemoBag("작업자 다가옴·멀어짐 (정상 ↔ 주의)", "작업자 2명이 다가왔다 멀어지기를 반복",
            D2 / "S04_사람_다가옴멀어짐"
            / "capstone_b2_04_worker_approach_recede_s00_static_run01"),
    DemoBag("크레인 이동 (정상 → 주의)", "움직이는 크레인 앞으로 사람·자전거가 튀어나옴",
            D2 / "S10_크레인이동_대각선튀어나옴"
            / "capstone_b2_12_crane_dartout_s00_static_run01"),
    DemoBag("작업자 바로 앞 (경고)", "작업자가 크레인 앞 1 m에 서 있음",
            D1 / "S2_거리스윕_3명" / "cap02_row_sweep_3p_1_50_s00_x001.0m_run01"),
    DemoBag("실측 · LiDAR만 · 근접 통과 (주의 → 경고 → 주의)", "실제 녹화: 2명이 센서 바로 앞을 지나감 "
            "(크레인 없음, 가상 앞면)",
            DR / "S09_근접통과_2명_나란히걷기"
            / "real_20261119_150530_s09_near_pass_pair_walk"),
]

LEVEL_STYLE = {   # background, text colour (same hues as the overlay band)
    "IDLE": ("#3a3f47", "#d0d4da"),
    "PREP": ("#2f4a6d", "#e8eaed"),
    "NORMAL": ("#1e8e3e", "#ffffff"),
    "CAUTION": ("#f2b705", "#1b1b1b"),
    "WARNING": ("#d93025", "#ffffff"),
    "FAULT": ("#6b2fa3", "#ffffff"),
}
WATCHED_TOPICS = ("/point_cloud_A", "/livox/points", "/lidar/objects",
                  "/risk/state", "/rgb", "/fusion/objects")

STYLE = """
QWidget { font-family: 'Noto Sans CJK KR'; font-size: 14px; color: #e8eaed;
          background: #202124; }
QLabel#h1 { font-size: 19px; font-weight: bold; }
QLabel#section { font-size: 12px; color: #9aa0a6; font-weight: bold; }
QLabel#hint { color: #9aa0a6; font-size: 12px; }
QListWidget { background: #2b2c2f; border: 1px solid #3c4043;
              border-radius: 6px; }
QListWidget::item { padding: 5px 6px; border-bottom: 1px solid #3c4043; }
QListWidget::item:selected { background: #174ea6; }
QPushButton { background: #3c4043; border: none; border-radius: 6px;
              padding: 6px 12px; }
QPushButton#start { background: #1e8e3e; font-size: 19px; font-weight: bold;
                    padding: 10px; }
QPushButton#stop { background: #c5221f; font-size: 19px; font-weight: bold;
                   padding: 10px; }
QPushButton:disabled, QPushButton#start:disabled,
QPushButton#stop:disabled { background: #2b2c2f; color: #5f6368; }
QProgressBar { background: #2b2c2f; border: none; border-radius: 5px;
               max-height: 14px; }
QProgressBar::chunk { background: #8ab4f8; border-radius: 5px; }
QToolButton { border: none; color: #8ab4f8; font-size: 13px; }
QPlainTextEdit { background: #111; font-family: monospace; font-size: 11px; }
QComboBox, QDoubleSpinBox { background: #2b2c2f; border: 1px solid #3c4043;
                            border-radius: 4px; padding: 2px 6px; }
QScrollArea { border: none; }
"""


def fmt_time(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


# ---- bag ------------------------------------------------------------------
@dataclass
class BagInfo:
    path: Path            # directory given (scenario folder or bag folder)
    bag_dir: Path         # folder with metadata.yaml and *.db3
    files: list
    size: int
    dataset: str          # "1차" / "2차" / "실측" / "" (unknown)
    lidar_topic: str
    first_ns: int         # LiDAR header stamps (sensor time)
    last_ns: int
    realtime_rate: float  # bag record span / sensor stamp span

    @property
    def sensor_s(self):
        return (self.last_ns - self.first_ns) / 1e9


def _find_bag_dir(path):
    path = Path(path)
    for cand in (path, path / "bag"):
        if cand.is_dir() and list(cand.glob("*.db3")):
            return cand
    subs = [p for p in path.iterdir() if p.is_dir()] if path.is_dir() else []
    found = [s / "bag" for s in subs if list((s / "bag").glob("*.db3"))]
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(f"이 폴더에서 bag(.db3)을 찾지 못했습니다: {path}")


def _header_ns(blob):
    # CDR: 4-byte encapsulation, then std_msgs/Header stamp (int32, uint32)
    sec = int.from_bytes(blob[4:8], "little", signed=True)
    nsec = int.from_bytes(blob[8:12], "little")
    return sec * 1_000_000_000 + nsec


def _edge(db3, topic, order):
    db = sqlite3.connect("file:" + urllib.parse.quote(str(db3))
                         + "?mode=ro&immutable=1", uri=True)
    try:
        row = db.execute("select id from topics where name=?",
                         (topic,)).fetchone()
        if row is None:
            return None
        return db.execute(
            "select timestamp, substr(data,1,12) from messages where "
            f"topic_id=? order by timestamp {order} limit 1",
            (row[0],)).fetchone()
    finally:
        db.close()


def _topics(db3):
    db = sqlite3.connect("file:" + urllib.parse.quote(str(db3))
                         + "?mode=ro&immutable=1", uri=True)
    try:
        return {r[0] for r in db.execute("select name from topics")}
    finally:
        db.close()


def guess_dataset(path, topics):
    text = str(path)
    if "/livox/points" in topics or "실측" in text:
        return "실측"
    if "20261009" in text:
        return "1차"
    if "20261122" in text or "2차" in text:
        return "2차"
    return ""


def read_bag_info(path):
    bag_dir = _find_bag_dir(path)
    files = sorted(bag_dir.glob("*.db3"))
    topics = _topics(files[0])
    lidar = "/livox/points" if "/livox/points" in topics else "/point_cloud_A"
    first, last = _edge(files[0], lidar, "asc"), _edge(files[-1], lidar, "desc")
    if first is None or last is None:
        raise ValueError(f"bag에 LiDAR 토픽({lidar})이 없습니다")
    first_ns, last_ns = _header_ns(first[1]), _header_ns(last[1])
    rate = 1.0
    if last_ns > first_ns:
        rate = round((last[0] - first[0]) / (last_ns - first_ns), 2)
    every = sorted(p for p in bag_dir.iterdir() if p.is_file())
    return BagInfo(Path(path), bag_dir, every, sum(p.stat().st_size
                                                   for p in every),
                   guess_dataset(path, topics), lidar, first_ns, last_ns, rate)


class Preread(QThread):
    """Read every bag file once (page cache) with progress."""
    progress = pyqtSignal(float, float)    # fraction, seconds left
    done = pyqtSignal(bool, str, float)    # ok, error, seconds

    def __init__(self, files):
        super().__init__()
        self.files = files
        self.cancel = False

    def run(self):
        got, start, last_emit = 0, time.monotonic(), 0.0
        try:
            # stat inside try: a disk unplugged after the scene was chosen
            # must end with done, not kill the thread (window stuck)
            total = sum(f.stat().st_size for f in self.files) or 1
            for f in self.files:
                with open(f, "rb", buffering=0) as fh:
                    while not self.cancel:
                        chunk = fh.read(8 << 20)
                        if not chunk:
                            break
                        got += len(chunk)
                        now = time.monotonic()
                        if now - last_emit > 0.25:
                            last_emit = now
                            speed = got / max(now - start, 1e-3)
                            self.progress.emit(got / total,
                                               (total - got) / speed)
                if self.cancel:
                    break
        except Exception as exc:   # always answer with done
            self.done.emit(False, f"bag을 읽지 못했습니다: {exc}",
                           time.monotonic() - start)
            return
        self.done.emit(not self.cancel, "", time.monotonic() - start)


# ---- ROS side ---------------------------------------------------------------
class RosWatcher(QObject):
    state = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
        from std_msgs.msg import String
        self.rclpy = rclpy
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("crane_demo_window")
        self.node.create_subscription(String, "/risk/state", self._on_state,
                                      10)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except Exception:   # shutdown while waiting
            pass

    def _on_state(self, msg):
        try:
            self.state.emit(json.loads(msg.data))
        except ValueError:
            pass

    def busy_topics(self):
        busy = []
        for topic in WATCHED_TOPICS:
            pubs = self.node.get_publishers_info_by_topic(topic)
            if pubs:
                busy.append(f"{topic} ({', '.join(sorted({p.node_name for p in pubs}))})")
        return busy

    def node_names(self):
        return sorted(f"{ns.rstrip('/')}/{name}" for name, ns in
                      self.node.get_node_names_and_namespaces()
                      if name != "crane_demo_window")

    def close(self):
        try:
            self.executor.shutdown(timeout_sec=1.0)
            self.node.destroy_node()
            self.rclpy.try_shutdown()
        except Exception:
            pass


def _child_setup():
    # Default SIGINT even if this window was started with SIGINT ignored
    # ("... &" in a script): otherwise the nodes inherit SIG_IGN and stop
    # through rclpy's handler with an ExternalShutdownException traceback.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    # If this window dies without stopping the run, launch gets SIGINT.
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.prctl(1, signal.SIGINT)   # PR_SET_PDEATHSIG


def _sysrec_setup():
    # The recorder ends with the window, also if the window is killed.
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG


def prune_logs(folder, keep):
    """Delete the files of all but the newest `keep` sessions in folder
    (session = file name before the first "_", e.g. 20261207-091500)."""
    sessions = {}
    for f in folder.iterdir():
        if f.is_file() and "_" in f.name:
            sessions.setdefault(f.name.split("_", 1)[0], []).append(f)
    for name in sorted(sessions)[:max(0, len(sessions) - keep)]:
        for f in sessions[name]:
            try:
                f.unlink()
            except OSError:
                pass


def group_pids(pgid):
    """Live processes of the run's process group (own processes only)."""
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
            if int(fields[2]) == pgid and fields[0] != "Z":
                pids.append(int(entry))
        except (OSError, IndexError, ValueError):
            continue
    return pids


class LaunchRun(QObject):
    """ros2 launch in its own process group; output lines as a signal."""
    line = pyqtSignal(str)
    exited = pyqtSignal(int)

    def __init__(self, cmd, env):
        super().__init__()
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1, env=env,
            cwd=str(REPO), start_new_session=True, preexec_fn=_child_setup)
        self.pgid = self.proc.pid
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for text in self.proc.stdout:
            self.line.emit(text.rstrip("\n"))
        self.exited.emit(self.proc.wait())

    def alive(self):
        return self.proc.poll() is None

    def signal_group(self, sig):
        try:
            os.killpg(self.pgid, sig)
        except ProcessLookupError:
            pass


# ---- RViz layout -------------------------------------------------------------
def dock_state(width, height, image_width):
    """QMainWindow state for RViz: Displays panel hidden, the image dock in
    the left area image_width px wide, 3D view on the right (None: no image
    dock)."""
    win = QMainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.setCentralWidget(QWidget())
    tools = win.addToolBar("Tools")
    tools.setObjectName("Tools")
    displays = QDockWidget("Displays")
    displays.setObjectName("Displays")
    win.addDockWidget(Qt.LeftDockWidgetArea, displays)
    image = None
    if image_width:
        image = QDockWidget(IMAGE_DOCK)
        image.setObjectName(IMAGE_DOCK)
        image.setWidget(QWidget())
        win.addDockWidget(Qt.LeftDockWidgetArea, image)
    win.resize(width, height)
    win.show()
    displays.hide()
    QApplication.processEvents()
    if image is not None:
        win.resizeDocks([image], [image_width], Qt.Horizontal)
        QApplication.processEvents()
    state = bytes(win.saveState()).hex()
    win.close()
    win.deleteLater()
    return state


def write_rviz_config(path, x, y, width, height, real):
    cfg = yaml.safe_load(RVIZ_TEMPLATE.read_text())
    vm = cfg["Visualization Manager"]
    image_width = None
    if real:
        # Real recording: no crane frame and no camera overlay. View from
        # behind the sensor (world origin) towards the virtual front (x=2).
        vm["Displays"] = [d for d in vm["Displays"]
                          if not d["Class"].endswith("/Image")]
        for d in vm["Displays"]:   # background cloud: off in the template
            if d.get("Name", "").startswith("Preprocessed"):
                d["Enabled"] = d["Value"] = True
        for d in vm["Displays"]:
            if d["Class"].endswith("/Grid"):
                d["Reference Frame"] = "<Fixed Frame>"
                d["Offset"] = {"X": 15, "Y": 0, "Z": 0}
                d["Name"] = "Grid (world, 10 m)"
        view = vm["Views"]["Current"]
        view.update({"Target Frame": "<Fixed Frame>", "Distance": 34.0,
                     "Focal Point": {"X": 10.0, "Y": 0.0, "Z": 0.0},
                     "Yaw": 3.14, "Pitch": 0.62})
    else:
        image_width = int(width * 0.5)   # camera left, 3D view right
    cfg["Window Geometry"] = {
        "Displays": {"collapsed": False},
        **({IMAGE_DOCK: {"collapsed": False}} if image_width else {}),
        "Height": height, "Width": width, "X": x, "Y": y,
        "Hide Left Dock": False, "Hide Right Dock": True,
        "QMainWindow State": dock_state(width, height, image_width),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Written by demo/crane_demo.py for one run "
                    "(template: config/rviz/crane_demo.rviz)\n"
                    + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))


# ---- window ----------------------------------------------------------------
def window_width(area):
    return max(360, min(460, int(area.width() * 0.25)))


class Collapsible(QWidget):

    def __init__(self, title, body):
        super().__init__()
        self.title, self.body = title, body
        self.button = QToolButton(text=f"▸ {title}")
        self.button.setCheckable(True)
        body.setVisible(False)
        self.button.toggled.connect(self.toggle)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.button, alignment=Qt.AlignLeft)
        lay.addWidget(body)

    def toggle(self, on):
        self.body.setVisible(on)
        self.button.setText(f"{'▾' if on else '▸'} {self.title}")


class DemoWindow(QWidget):

    def __init__(self, ros, log_file=None, overlay_draw_log=None):
        super().__init__()
        self.ros = ros
        self.log_file = open(log_file, "a") if log_file else None
        self.overlay_draw_log = overlay_draw_log
        self.session = time.strftime("%Y%m%d-%H%M%S")
        self.sysrec_proc = None
        try:
            DEMO_LOGS.mkdir(parents=True, exist_ok=True)
            prune_logs(DEMO_LOGS, LOG_KEEP_SESSIONS - 1)
            self.disk_log = open(DEMO_LOGS / f"{self.session}_window.log", "a")
        except OSError:
            self.disk_log = None
        self.info_cache = {}
        self.bag = None            # BagInfo of the selection
        self.phase = "idle"        # idle preread launching running stopping
        self.run = None            # LaunchRun
        self.preread = None
        self.closing = False
        self.run_record = None     # what happened in the current run
        self.records = []
        self.setWindowTitle("골리앗 크레인 상황인식")
        self.setStyleSheet(STYLE)
        self._build()
        ros.state.connect(self.on_state)
        self.select_row(0)
        self.set_idle_level()
        self.status_text("idle", "준비됨")

    # ---- layout ---------------------------------------------------------------
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(widgetResizable=True)
        outer.addWidget(scroll)
        inner = QWidget()
        scroll.setWidget(inner)
        root = QVBoxLayout(inner)
        root.setSpacing(7)
        root.addWidget(QLabel("골리앗 크레인 상황인식", objectName="h1"))

        self.level_box = QFrame()
        lv = QVBoxLayout(self.level_box)
        lv.setContentsMargins(8, 6, 8, 8)
        self.level_label = QLabel(alignment=Qt.AlignCenter)
        self.level_detail = QLabel(alignment=Qt.AlignCenter, wordWrap=True)
        lv.addWidget(self.level_label)
        lv.addWidget(self.level_detail)
        self.level_box.setMinimumHeight(
            150 if QApplication.primaryScreen().availableGeometry().height()
            > 900 else 118)
        root.addWidget(self.level_box)

        prog = QHBoxLayout()
        self.progress = QProgressBar(textVisible=False, maximum=1000)
        self.time_label = QLabel("0:00 / 0:00")
        prog.addWidget(self.progress, 1)
        prog.addWidget(self.time_label)
        root.addLayout(prog)
        self.status = QLabel(wordWrap=True)
        self.status.setMinimumHeight(40)
        self.status.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        root.addWidget(self.status)

        root.addWidget(QLabel("1. 장면 고르기", objectName="section"))
        self.bag_list = QListWidget()
        for bag in DEMO_BAGS:
            item = QListWidgetItem(bag.title)
            item.setData(Qt.UserRole, bag.path)
            item.setData(Qt.UserRole + 1, bag.note)
            item.setToolTip(f"{bag.note}\n{bag.path}")
            self.bag_list.addItem(item)
        self.bag_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.bag_list.setMinimumHeight(7 * 33 + 4)
        self.bag_list.currentItemChanged.connect(self.on_select)
        root.addWidget(self.bag_list, 1)
        row = QHBoxLayout()
        self.open_btn = QPushButton("다른 bag 폴더 열기…")
        self.open_btn.clicked.connect(self.open_folder)
        self.dataset_combo = QComboBox()
        self.dataset_combo.addItem("자동", "")
        for ds in DATASETS.values():
            self.dataset_combo.addItem(ds.label, ds.key)
        self.dataset_combo.setToolTip("bag을 고르면 자동으로 정해집니다. "
                                      "맞지 않을 때만 바꾸세요.")
        self.dataset_combo.currentIndexChanged.connect(self.apply_defaults)
        row.addWidget(self.open_btn)
        row.addStretch(1)
        row.addWidget(QLabel("데이터"))
        row.addWidget(self.dataset_combo)
        root.addLayout(row)
        self.bag_label = QLabel(objectName="hint", wordWrap=True)
        root.addWidget(self.bag_label)

        root.addWidget(QLabel("2. 시작", objectName="section"))
        buttons = QHBoxLayout()
        self.start_btn = QPushButton("▶  시작", objectName="start")
        self.stop_btn = QPushButton("■  정지", objectName="stop")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        buttons.addWidget(self.start_btn, 2)
        buttons.addWidget(self.stop_btn, 1)
        root.addLayout(buttons)

        adv = QWidget()
        form = QFormLayout(adv)
        form.setContentsMargins(4, 0, 0, 0)
        self.rate = QDoubleSpinBox(decimals=2, minimum=0.1, maximum=10.0,
                                   singleStep=0.1)
        self.rate_note = QLabel(objectName="hint")
        rate_row = QHBoxLayout()
        rate_row.addWidget(self.rate)
        rate_row.addWidget(self.rate_note, 1)
        form.addRow("재생 배속", rate_row)
        self.loop = QCheckBox("끝나면 처음부터 다시 재생")
        self.camera = QCheckBox("카메라 인식 (YOLO)")
        self.fusion = QCheckBox("카메라–LiDAR 퓨전과 영상 표시")
        self.rviz = QCheckBox("3차원 화면 (RViz)", checked=True)
        self.sysrec = QCheckBox("시스템 상태 기록 (CPU·온도, 1초마다)",
                                checked=True)
        self.sysrec.setToolTip(str(DEMO_LOGS))
        self.camera.toggled.connect(self._camera_toggled)
        self.sysrec.toggled.connect(self._sysrec_toggled)
        for box in (self.loop, self.camera, self.fusion, self.rviz,
                    self.sysrec):
            form.addRow("", box)
        self.adv_note = QLabel(objectName="hint", wordWrap=True)
        form.addRow("", self.adv_note)
        root.addWidget(Collapsible("고급 설정", adv))
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(4000)
        self.log.setMinimumHeight(180)
        root.addWidget(Collapsible("로그 보기", self.log))
        self.busy_widgets = [self.bag_list, self.open_btn, self.dataset_combo,
                             adv]
        self.update_buttons()

    def _sysrec_toggled(self, on):
        if on:
            self.start_sysrec()
        else:
            self.stop_sysrec()

    def start_sysrec(self):
        if self.sysrec_proc is not None and self.sysrec_proc.poll() is None:
            return
        out = DEMO_LOGS / f"{self.session}_sysrec.jsonl"
        try:
            self.sysrec_proc = subprocess.Popen(
                [sys.executable, "-I", str(SYSREC), str(out),
                 str(DEMO_LOGS / f"{self.session}_sysrec_alert.txt")],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, preexec_fn=_sysrec_setup)
            self.write_log(f"[창] 시스템 상태 기록 시작: {out}")
        except OSError as exc:
            self.sysrec_proc = None
            self.write_log(f"[창] 시스템 상태 기록을 시작하지 못했습니다: {exc}")

    def stop_sysrec(self):
        proc, self.sysrec_proc = self.sysrec_proc, None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self.write_log("[창] 시스템 상태 기록 끝")

    def _camera_toggled(self, on):
        self.fusion.setEnabled(on and not self.is_real())
        if not on:
            self.fusion.setChecked(False)

    # ---- display -------------------------------------------------------------
    def show_level(self, key, title, detail=""):
        bg, fg = LEVEL_STYLE[key]
        self.level_box.setStyleSheet(
            f"QFrame {{ background: {bg}; border-radius: 12px; }}"
            f"QLabel {{ background: transparent; color: {fg}; }}")
        size = 60 if len(title) <= 2 else 40
        self.level_label.setText(
            f"<span style='font-size:{size}px; font-weight:bold'>{title}</span>")
        self.level_detail.setText(
            f"<span style='font-size:16px'>{detail}</span>")
        self.level_key = key

    def set_idle_level(self, detail="장면을 고르고 시작을 누르세요"):
        self.show_level("IDLE", "대기", detail)

    def status_text(self, kind, text):
        color = {"idle": "#9aa0a6", "busy": "#8ab4f8", "run": "#81c995",
                 "warn": "#fdd663", "error": "#f28b82"}[kind]
        icon = {"idle": "●", "busy": "◌", "run": "▶", "warn": "⚠",
                "error": "⚠"}[kind]
        self.status.setText(f"<span style='color:{color}'>{icon} {text}</span>")
        self.status_kind = kind
        self.write_log(f"[창] 상태: {text}")

    def set_progress(self, frac, total_s):
        frac = min(max(frac, 0.0), 1.0)
        self.progress.setValue(int(1000 * frac))
        self.time_label.setText(f"{fmt_time(frac * total_s)} / "
                                f"{fmt_time(total_s)}")

    def write_log(self, text):
        stamp = time.strftime("%H:%M:%S")
        self.log.appendPlainText(f"{stamp} {text}")
        if self.log_file:
            self.log_file.write(f"{stamp} {text}\n")
            self.log_file.flush()
        if self.disk_log:
            # written to disk at once: the 12/07 reset left no window log
            try:
                self.disk_log.write(f"{time.strftime('%Y-%m-%d')} {stamp} "
                                    f"{text}\n")
                self.disk_log.flush()
                os.fsync(self.disk_log.fileno())
            except (OSError, ValueError):
                pass

    def update_buttons(self):
        idle = self.phase == "idle"
        self.start_btn.setEnabled(idle and self.bag is not None)
        self.stop_btn.setEnabled(not idle and self.phase != "stopping")
        for w in self.busy_widgets:
            w.setEnabled(idle)

    # ---- selection -----------------------------------------------------------
    def select_row(self, row):
        self.bag_list.setCurrentRow(row)

    def on_select(self, item, _prev=None):
        if item is None:
            return
        path = Path(item.data(Qt.UserRole))
        try:
            if path not in self.info_cache:
                self.info_cache[path] = read_bag_info(path)
            self.bag = self.info_cache[path]
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.bag = None
            self.bag_label.setText(f"<span style='color:#f28b82'>{exc}</span>")
            self.update_buttons()
            return
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.setCurrentIndex(0)
        self.dataset_combo.blockSignals(False)
        self.apply_defaults()

    def dataset(self):
        key = self.dataset_combo.currentData() or (self.bag.dataset
                                                   if self.bag else "")
        return DATASETS.get(key)

    def is_real(self):
        ds = self.dataset()
        return bool(ds and ds.real)

    def apply_defaults(self, *_):
        if self.bag is None:
            return
        ds = self.dataset()
        real = self.is_real()
        self.rate.setValue(self.bag.realtime_rate)
        self.rate_note.setText(f"실시간 = {self.bag.realtime_rate:.2f}")
        self.loop.setChecked(self.bag.sensor_s * 1.0 < LOOP_DEFAULT_BELOW_S)
        self.camera.setEnabled(not real)
        self.camera.setChecked(not real)
        self.fusion.setChecked(not real)
        self.fusion.setEnabled(not real)
        self.adv_note.setText("실측 데이터는 LiDAR만 실행합니다 "
                              "(카메라·퓨전·영상 표시 끔)." if real else "")
        auto = "bag에서 자동으로 정함" if not self.dataset_combo.currentData() \
            else "직접 고름"
        what = (f"데이터: {ds.label} ({auto})" if ds else
                "<span style='color:#f28b82'>데이터 종류를 알 수 없습니다. "
                "오른쪽 '데이터'에서 골라 주세요.</span>")
        item = self.bag_list.currentItem()
        note = item.data(Qt.UserRole + 1) if item is not None else None
        self.bag_label.setText(
            (f"<span style='color:#e8eaed'>{note}</span><br>" if note else "")
            + f"{what} · 길이 {fmt_time(self.bag.sensor_s)} · "
            f"{self.bag.size / 1e9:.1f} GB")
        self.set_progress(0, self.bag.sensor_s * self.bag.realtime_rate
                          / self.rate.value())
        self.update_buttons()

    def open_folder(self):
        start = str(DATA) if DATA.is_dir() else str(Path.home())
        path = QFileDialog.getExistingDirectory(self, "bag 폴더 선택", start)
        if path:
            self.add_bag(Path(path))

    def add_bag(self, path):
        try:
            info = read_bag_info(path)
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.status_text("error", str(exc))
            return
        self.info_cache[path] = info
        item = QListWidgetItem(f"선택한 폴더: {path.name}")
        item.setData(Qt.UserRole, path)
        item.setData(Qt.UserRole + 1, str(path.parent))
        item.setToolTip(str(path))
        self.bag_list.addItem(item)
        self.bag_list.setCurrentItem(item)

    # ---- start -----------------------------------------------------------------
    def start(self):
        if self.phase != "idle" or self.bag is None:
            return
        ds = self.dataset()
        if ds is None:
            self.status_text("error", "데이터 종류를 골라 주세요 "
                             "('데이터' 상자).")
            return
        busy = self.ros.busy_topics()
        if busy:
            self.show_level("FAULT", "시작 못 함",
                            "다른 프로그램이 같은 토픽을 쓰고 있습니다")
            self.status_text("error", "같은 ROS 도메인(11)에서 다른 프로그램이 "
                             "센서·위험 토픽을 내보내고 있습니다. 그 프로그램을 "
                             "끈 뒤 다시 시작하세요. (로그 보기)")
            self.write_log("[창] 이미 있는 퍼블리셔: " + "; ".join(busy))
            return
        self.run_record = {
            "bag": str(self.bag.path), "dataset": ds.key,
            "rate": self.rate.value(), "loop": self.loop.isChecked(),
            "camera": self.camera.isChecked(), "fusion": self.fusion.isChecked(),
            "start_wall": time.time(), "levels": [], "faults": [],
            "errors": [], "tracebacks": 0, "first_state_wall": None,
            "bag_play_start_wall": None, "passes": 0}
        self.write_log(f"[창] 시작: {self.bag.path} ({ds.label}, 배속 "
                       f"{self.rate.value():.2f}, 반복 "
                       f"{'켬' if self.loop.isChecked() else '끔'})")
        self.phase = "preread"
        self.update_buttons()
        self.show_level("PREP", "준비 중", "데이터를 미리 읽고 있습니다")
        self.status_text("busy", "준비 중: 데이터 미리 읽는 중")
        self.preread = Preread(self.bag.files)
        self.preread.progress.connect(self.on_preread_progress)
        self.preread.done.connect(self.on_preread_done)
        self.preread.start()

    def on_preread_progress(self, frac, left):
        self.status.setText(
            f"<span style='color:#8ab4f8'>◌ 준비 중: 데이터 미리 읽는 중 "
            f"({frac * 100:.0f}%, 약 {fmt_time(left)} 남음)</span>")

    def on_preread_done(self, ok, error, seconds):
        self.preread = None
        if self.run_record is not None:
            self.run_record["preread_s"] = round(seconds, 1)
        self.write_log(f"[창] 미리 읽기 {'끝' if ok else '중단'}: "
                       f"{seconds:.1f} s, {self.bag.size / 1e9:.2f} GB")
        if not ok:
            self.phase = "idle"
            self.update_buttons()
            self.finish_record("error" if error else "stopped")
            if error:
                self.show_level("FAULT", "오류", "")
                self.status_text("error", error)
            else:
                self.set_idle_level("정지했습니다")
                self.status_text("idle", "정지했습니다")
            self.after_stop()
            return
        self.launch()

    def launch_command(self):
        ds = self.dataset()
        real = ds.real
        camera = self.camera.isChecked() and not real
        fusion = self.fusion.isChecked() and camera
        loop = self.loop.isChecked()
        args = [
            f"params_file:={REPO / ds.params}",
            f"bag_path:={self.bag.bag_dir}",
            f"bag_rate:={self.rate.value():.2f}",
            f"exit_on_bag_end:={'false' if loop else 'true'}",
            f"fusion_dir:={REPO}",
            f"enable_camera:={str(camera).lower()}",
            f"enable_fusion:={str(fusion).lower()}",
            f"enable_overlay:={str(fusion).lower()}",
        ]
        if fusion:
            overlay = ["stabilize:=true"]
            if self.overlay_draw_log:      # test hook
                overlay.append(f"draw_log:={self.overlay_draw_log}")
            args += [f"fusion_overrides:=max_wait_s:={FUSION_MAX_WAIT_S:g}",
                     "overlay_overrides:=" + " ".join(overlay)]
        play_args = ["-d", f"{PLAY_DELAY_S:g}"]
        if real:
            args += REAL_LAUNCH_ARGS[:3]
            play_args += REAL_LAUNCH_ARGS[3].split(":=", 1)[1].split()
            args.append("bag_delay_s:=8.0")
        elif camera:
            args += [f"camera_python:={CAMERA_PYTHON}", "bag_delay_s:=15.0"]
        if loop:
            play_args.append("--loop")
        args.append("bag_play_args:=" + " ".join(play_args))
        if self.rviz.isChecked():
            cfg = RUNTIME / "crane_safety_demo.rviz"
            self.layout_windows(cfg, real)
            args += ["rviz:=true", f"rviz_config:={cfg}"]
        return ["ros2", "launch", str(REPO / "launch" / "crane_safety.launch.py")
                ] + args

    def layout_windows(self, cfg, real):
        """Window on the right edge, RViz in the rest of the screen."""
        area = self.screen().availableGeometry()
        frame_w = self.frameGeometry().width() - self.geometry().width()
        frame_h = self.frameGeometry().height() - self.geometry().height()
        width = window_width(area)
        self.setGeometry(area.right() + 1 - width - frame_w // 2,
                         area.top() + frame_h - frame_w // 2, width,
                         area.height() - frame_h)
        write_rviz_config(cfg, area.left(), area.top(),
                          area.width() - width - frame_w,
                          area.height() - frame_h, real)

    def launch(self):
        cmd = self.launch_command()
        env = dict(os.environ)
        env.setdefault("ROS_DOMAIN_ID", "11")
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.write_log("[창] 실행: " + " ".join(
            f"'{c}'" if " " in c else c for c in cmd))
        self.phase = "launching"
        self.update_buttons()
        self.show_level("PREP", "준비 중", "인식 프로그램을 켜는 중")
        wait = "약 15초" if self.camera.isChecked() and not self.is_real() \
            else "몇 초"
        self.status_text("busy", f"준비 중: 인식 프로그램을 켜는 중 ({wait})")
        self.got_state = False
        self.bag_done = False
        self.start_check = StartCheck(self.bag.first_ns)
        self.start_notices = []
        self.shown = None
        self.last_frac = 0.0
        self.stale_since = None
        try:
            self.run = LaunchRun(cmd, env)
        except OSError as exc:
            self.phase = "idle"
            self.update_buttons()
            self.show_level("FAULT", "오류", "")
            self.status_text("error", f"실행하지 못했습니다: {exc}")
            self.finish_record("error")
            return
        self.run.line.connect(self.on_line)
        self.run.exited.connect(self.on_exit)

    # ---- running ---------------------------------------------------------------
    def on_line(self, text):
        self.write_log(text)
        rec = self.run_record
        if "Traceback (most recent call last)" in text and rec is not None:
            rec["tracebacks"] += 1
        if text.startswith("[INFO] [bag_play") and "process started" in text:
            if rec is not None and rec["bag_play_start_wall"] is None:
                rec["bag_play_start_wall"] = time.time()
            if self.phase == "launching":
                self.phase = "running"
                self.update_buttons()
                self.status_text("run", self.running_text())
        elif text.startswith("[INFO] [bag_play") and "process has" in text:
            self.bag_done = True
        if "Caught exception in launch" in text:
            self.fail("실행 설정 오류: " + text.split("traceback):", 1)[-1]
                      .strip())
        elif ("process has died" in text and self.bag_done
              and not text.startswith("[ERROR] [bag_play")):
            # bag ended: launch is shutting every node down; a node that
            # exits non-zero now is not a failure of the run
            self.write_log("[창] bag이 끝난 뒤의 종료 중 노드 종료 코드는 "
                           "오류로 보지 않습니다.")
        elif "process has died" in text and self.phase in ("launching",
                                                          "running"):
            name = text.split("]")[1].lstrip(" [").rsplit("-", 1)[0]
            if name == "rviz2":
                self.write_log("[창] RViz 창이 닫혔습니다 (인식은 계속).")
                return
            code = text.rsplit("exit code", 1)[-1].strip(" ]'")
            self.fail(f"'{name}' 프로그램이 멈췄습니다 (종료 코드 {code}). "
                      "로그 보기에서 원인을 확인하세요.")

    def running_text(self):
        rate = self.rate.value()
        rt = self.bag.realtime_rate
        speed = "실시간" if abs(rate - rt) < 0.02 else f"실시간의 {rate / rt:.2f}배"
        loop = " · 반복 재생" if self.loop.isChecked() else ""
        return f"실행 중 (배속 {rate:.2f} = {speed}{loop})"

    def on_state(self, state):
        if self.phase not in ("launching", "running") or self.bag_done:
            return
        rec = self.run_record
        notices = self.start_check.feed(state)
        if notices:
            # Start of the bag lost (rare DDS discovery delay) or no TF at
            # the start: tell the presenter to restart the scene.
            self.start_notices += notices
            rec.setdefault("start_notices", []).extend(notices)
            for text in notices:
                self.write_log(f"[창] 시작 확인: {text}")
            self.status_text("warn", " / ".join(self.start_notices))
        fault = (state.get("fault") or {}).get("reason")
        if fault and not self.got_state:
            # Before the first result: no_input (waiting for the first
            # frame) and one-frame start-up faults (not_world_frame while
            # the TF arrives). Shown as 준비 중, kept in the run record.
            rec.setdefault("startup_faults", []).append(fault)
            return
        if not self.got_state:
            self.got_state = True
            rec["first_state_wall"] = time.time()
        if fault == "stale_input" and self.loop.isChecked():
            # The player restarting the bag leaves a gap longer than the
            # risk node's stale_input_s (0.5 s); shown only if it lasts.
            now = time.monotonic()
            self.stale_since = self.stale_since or now
            if now - self.stale_since < LOOP_GAP_HIDE_S:
                rec["loop_gap_faults"] = rec.get("loop_gap_faults", 0) + 1
                return
        else:
            self.stale_since = None
        level, title, detail = caption(state)
        if (level, detail) != getattr(self, "shown", None):
            self.shown = (level, detail)
            self.show_level(level, title, detail)
        seq = rec["levels"]
        if seq and seq[-1][0] == level:
            seq[-1][1] += 1
        else:
            seq.append([level, 1])
            self.write_log(f"[창] 위험 단계: {title} {detail}".rstrip())
        if fault:
            rec["faults"].append(fault)
        stamp = state.get("stamp_ns")
        if stamp:
            span = self.bag.last_ns - self.bag.first_ns
            frac = (stamp - self.bag.first_ns) / span if span else 0
            if frac < getattr(self, "last_frac", 0) - 0.5:
                rec["passes"] += 1    # loop restarted
            self.last_frac = frac
            self.set_progress(frac, self.bag.sensor_s * self.bag.realtime_rate
                              / self.rate.value())

    def fail(self, message):
        if self.run_record is not None:
            self.run_record["errors"].append(message)
        self.show_level("FAULT", "오류", "")
        self.status_text("error", message)
        self.error_shown = True
        self.stop(keep_status=True)

    def on_exit(self, rc):
        if self.run is None or self.sender() is not self.run:
            # poll_stop already finished this run (or it is an older run)
            self.write_log(f"[창] ros2 launch 종료 (코드 {rc}, 정리 끝난 뒤 도착)")
            return
        rec = self.run_record
        stopping = self.phase == "stopping"
        self.write_log(f"[창] ros2 launch 종료 (코드 {rc})")
        self.run_exit_rc = rc
        if not stopping:   # ended by itself: bag finished (or launch failed)
            if rc != 0 and not (rec and rec["errors"]):
                self.fail(f"인식 프로그램이 비정상 종료했습니다 (코드 {rc}). "
                          "로그 보기에서 원인을 확인하세요.")
                return
            self.phase = "stopping"
            self.stop_started = time.monotonic()
            self.finish_stop("ended")

    # ---- stop ---------------------------------------------------------------
    def stop(self, keep_status=False):
        if self.phase == "preread" and self.preread is not None:
            self.preread.cancel = True
            self.status_text("busy", "정지하는 중…")
            return
        if self.phase not in ("launching", "running") or self.run is None:
            return
        self.phase = "stopping"
        self.update_buttons()
        self.stop_keep_status = keep_status
        if not keep_status:
            self.status_text("busy", "정지하는 중… (모든 프로그램을 끄고 있습니다)")
        self.stop_started = time.monotonic()
        self.stop_stage = 0
        try:
            os.kill(self.run.proc.pid, signal.SIGINT)   # like Ctrl-C
        except ProcessLookupError:
            pass
        QTimer.singleShot(500, self.poll_stop)

    def poll_stop(self):
        if self.run is None:
            return
        waited = time.monotonic() - self.stop_started
        if self.run.alive():
            if self.stop_stage == 0 and waited > STOP_SIGINT_WAIT_S:
                self.write_log("[창] SIGINT 후 끝나지 않아 SIGTERM을 보냅니다")
                self.run.signal_group(signal.SIGTERM)
                self.stop_stage = 1
            elif self.stop_stage == 1 and waited > (STOP_SIGINT_WAIT_S
                                                    + STOP_SIGTERM_WAIT_S):
                self.write_log("[창] SIGTERM 후에도 남아 SIGKILL을 보냅니다")
                self.run.signal_group(signal.SIGKILL)
                self.stop_stage = 2
            QTimer.singleShot(300, self.poll_stop)
            return
        # on_exit (reader thread) may come later; finish here once.
        self.finish_stop("stopped")

    def finish_stop(self, how):
        run, self.run = self.run, None
        if run is None:
            return
        if run.alive():   # ended event before the process was reaped
            run.proc.wait(timeout=5)
        left = group_pids(run.pgid)
        if left:
            self.write_log(f"[창] 남은 프로세스 {left}: SIGKILL")
            run.signal_group(signal.SIGKILL)
            time.sleep(0.3)
        rec = self.run_record
        if rec is not None:
            rec["leftover_pids_before_kill"] = left
            rec["leftover_pids_after"] = group_pids(run.pgid)
            rec["stop_s"] = round(time.monotonic() - self.stop_started, 1)
            rec["launch_rc"] = run.proc.returncode
        errored = bool(rec and rec["errors"])
        self.phase = "idle"
        self.update_buttons()
        if errored:
            self.finish_record("error")
        elif how == "ended":
            self.set_idle_level("재생이 끝났습니다")
            if getattr(self, "start_notices", None):
                self.status_text("warn", "재생이 끝났습니다. "
                                 + " / ".join(self.start_notices))
            else:
                self.status_text("idle",
                                 "재생이 끝났습니다. 다시 보려면 시작을 누르세요.")
            self.set_progress(1.0, self.bag.sensor_s * self.bag.realtime_rate
                              / self.rate.value())
            self.finish_record("ended")
        else:
            self.set_idle_level("정지했습니다")
            self.status_text("idle", "정지했습니다")
            self.finish_record("stopped")
        self.after_stop()

    def finish_record(self, how):
        rec = self.run_record
        if rec is None:
            return
        rec["result"] = how
        rec["end_wall"] = time.time()
        self.records.append(rec)
        self.run_record = None
        seq = " → ".join(f"{lv}×{n}" for lv, n in rec["levels"]) or "(없음)"
        self.write_log(f"[창] 실행 기록: {how}, 위험 단계 {seq}, Traceback "
                       f"{rec['tracebacks']}, 오류 {rec['errors'] or '없음'}")

    def after_stop(self):
        if self.closing:
            self.stop_sysrec()
            self.ros.close()
            QApplication.quit()

    # ---- closing -------------------------------------------------------------
    def closeEvent(self, event):
        if self.phase == "idle":
            self.closing = True
            self.stop_sysrec()
            self.ros.close()
            event.accept()
            return
        event.ignore()          # close once everything has stopped
        if not self.closing:
            self.closing = True
            self.status_text("busy", "정지하는 중… 끝나면 창이 닫힙니다")
            if self.phase == "preread":
                self.stop()
            else:
                self.stop(keep_status=True)

    def request_close(self, *_):
        self.close()


# ---- test hooks -------------------------------------------------------------
class TestScript:
    """Runs [["select", row] | ["select_path", dir] | ["set", name, value] |
    ["start"] | ["wait", "running"|"idle"|"state", timeout_s] |
    ["sleep", s] | ["shot", file] | ["stop"] | ["close"] |
    ["nodes", label]] one after the other."""

    def __init__(self, win, steps, report):
        self.win, self.steps, self.report = win, list(steps), report
        self.extra = []
        QTimer.singleShot(1500, self.next)

    def next(self):
        if not self.steps:
            return
        step = self.steps.pop(0)
        w = self.win
        op = step[0]
        w.write_log(f"[test] {step}")
        if op == "select":
            w.select_row(step[1])
        elif op == "select_path":
            w.add_bag(Path(step[1]))
        elif op == "set":
            name, value = step[1], step[2]
            if name == "rate":
                w.rate.setValue(value)
            else:
                getattr(w, name).setChecked(bool(value))
        elif op == "expand":
            for c in w.findChildren(Collapsible):
                c.button.setChecked(bool(step[1]))
        elif op == "start":
            w.start()
        elif op == "stop":
            w.stop()
        elif op == "close":
            w.close()
            return
        elif op == "shot":
            QApplication.primaryScreen().grabWindow(0).save(step[1])
        elif op == "nodes":
            self.extra.append({"label": step[1], "nodes": w.ros.node_names(),
                               "time": time.time()})
            self.save()
        elif op in ("wait", "sleep"):
            if op == "sleep":
                QTimer.singleShot(int(step[1] * 1000), self.next)
                return
            self.wait_until = time.monotonic() + step[2]
            self.wait_for = step[1]
            QTimer.singleShot(200, self.poll)
            return
        elif op == "wait_level":
            self.wait_until = time.monotonic() + step[2]
            self.wait_for = ("level", step[1])
            QTimer.singleShot(200, self.poll)
            return
        self.save()
        QTimer.singleShot(300, self.next)

    def poll(self):
        w = self.win
        if isinstance(self.wait_for, tuple):
            ok = (w.phase in ("launching", "running")
                  and getattr(w, "level_key", None) == self.wait_for[1])
            if w.phase == "idle":
                ok = None   # run over
        else:
            ok = {"running": w.phase == "running" and w.got_state,
                  "idle": w.phase == "idle",
                  "state": getattr(w, "got_state", False)}[self.wait_for]
        if ok or ok is None or time.monotonic() > self.wait_until:
            if not ok:
                w.write_log(f"[test] wait {self.wait_for} timed out")
            QTimer.singleShot(100, self.next)
        else:
            QTimer.singleShot(200, self.poll)

    def save(self):
        if self.report:
            Path(self.report).write_text(json.dumps(
                {"runs": self.win.records, "checks": self.extra},
                ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test-script")
    ap.add_argument("--test-report")
    ap.add_argument("--log-file")
    ap.add_argument("--overlay-draw-log",
                    help="test hook: overlay draw_log file (one JSON line "
                    "per overlay image)")
    args = ap.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("crane_demo")
    ros = RosWatcher()
    win = DemoWindow(ros, args.log_file, args.overlay_draw_log)
    area = app.primaryScreen().availableGeometry()
    width = window_width(area)
    win.setGeometry(area.right() - width + 1, area.top(), width,
                    area.height())
    win.show()
    if win.sysrec.isChecked():
        win.start_sysrec()
    # SIGTERM / SIGHUP (session closed): stop the run like the close button.
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, lambda *_: QTimer.singleShot(0, win.request_close))
    tick = QTimer()          # lets Python run the signal handlers
    tick.start(300)
    tick.timeout.connect(lambda: None)
    script = None
    if args.test_script:
        script = TestScript(win, json.loads(Path(args.test_script).read_text()),
                            args.test_report)
    rc = app.exec_()
    if script:
        script.save()
    ros.close()
    sys.exit(rc)


if __name__ == "__main__":
    main()
