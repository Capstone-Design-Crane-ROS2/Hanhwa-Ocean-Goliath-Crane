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
box overrides it. 실측 runs with the topic remaps and world TF of
tools/run_real_bags.sh; from an SSD/RAM copy also with camera recognition,
fusion and overlay (camera_A / OS1_A aliases, camera_info), else LiDAR only.

Test hooks (not needed for the demo): --test-script FILE runs the steps in
the JSON file (select / start / wait / shot / stop / close), --test-report
FILE writes what happened in each run; --log-file FILE copies the log.
"""

import argparse
import copy
import ctypes
import json
import math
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
from PyQt5.QtCore import (QObject, QSize, Qt, QTemporaryDir, QThread,
                          QTimer, pyqtSignal)
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMainWindow, QPlainTextEdit, QProgressBar, QPushButton,
    QScrollArea, QToolButton, QVBoxLayout, QWidget)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "fusion"))
from start_check import StartCheck  # noqa: E402
from risk_band import caption  # noqa: E402
from crane_button import CraneStartButton
from hero_view import HeroView
from loading_feed import LoadingFeed
from scene_list import KIND_ROLE, ROW_H, SceneDelegate, kinds_for  # noqa: E402

RUNTIME = REPO / "demo" / "runtime"        # per-run RViz copy (gitignored)
RVIZ_TEMPLATE = REPO / "config" / "rviz" / "crane_demo.rviz"
IMAGE_DOCK = "카메라 영상 + 위험 단계"     # Image display name in the template
SIM_IMAGE_DOCK = "카메라 영상 (인식 결과)"   # shown name, simulation
REAL_IMAGE_DOCK = "카메라 영상 (실측 원본)"   # real recording, raw camera
REAL_IMAGE_TOPIC = "/camera/camera/color/image_raw"   # remapped to /rgb
REAL_INFO_TOPIC = "/camera/camera/color/camera_info"   # -> /camera_info
CAMERA_PYTHON = Path.home() / "venv_camera" / "bin" / "python"
DATA = Path("/srv/capstone_data")
D1 = DATA / "캡스톤디자인2_ROSbag_20261009"
D2 = DATA / "캡스톤디자인2_ROSbag_2차_20261122"
DR = DATA / "캡스톤디자인2_ROSbag_실측_20261119"
# Copies of bags on the internal SSD (demo/copy_to_ssd.py), same paths below
# DATA. The USB disk reads about 45-50 MB/s whatever the request size or
# thread count (2026-12-10), so a 5 GB bag takes ~110 s to preread; the SSD
# copy takes a few seconds and survives a reboot.
SSD_BAGS = Path.home() / "capstone_rt" / "bag_cache"
# Compressed SSD copies (copy_to_ssd.py): <bag>/<file>.zst + manifest.json
# (name, size, sha256 of every original file; lossless zstd). On start the
# scene is unpacked into RAM and played from there, byte-identical.
# one folder per window (pid): closing one window must not remove the
# scene another open window is unpacking or playing (seen 12/10)
RAM_ROOT = Path("/dev/shm") / f"crane_demo_{os.getuid()}"
RAM_BAGS = RAM_ROOT / str(os.getpid())
MANIFEST = "manifest.json"
# RViz on the Intel GPU through VirtualGL (the remote desktop has no GPU,
# so RViz otherwise draws with the CPU: ~150 % CPU, 12/10). Used if present.
RVIZ_GPU = Path.home() / "capstone_rt" / "vgl" / "rviz_gpu.sh"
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
    "/camera/camera/color/image_raw:=/rgb "
    "/camera/camera/color/camera_info:=/camera_info",
    # world -> camera_link (ground plane, see the YAML); then the names the
    # fusion uses: camera_A (x right, y up, looking along -z = the optical
    # frame turned 180 deg about x) and OS1_A (= livox_frame)
    "static_tf:=-0.035717 0.021043 2.846782 0.018209 0.24351 -0.023934 "
    "0.969432 world camera_link;"
    "0 0 0 1 0 0 0 camera_color_optical_frame camera_A;"
    "0 0 0 0 0 0 1 livox_frame OS1_A",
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

# The panel's scene list: every scenario folder of the three datasets once,
# grouped. A curated DEMO_BAGS entry stands in for its scenario (tested
# run, title with the risk levels); other scenarios use their first run
# and a title made from the folder name.
SCENE_GROUPS = (("1차 시뮬레이션", D1), ("2차 시뮬레이션", D2), ("실측", DR))
SCENE_TITLES = {   # scenario folder -> list name (else from the folder)
    "S1a_클래스갤러리_차량": "차량 갤러리 (차종 인식)",
    "S1b_클래스갤러리_소품": "소품 갤러리 (콘·드럼 등)",
    "S4_차량방향_8방향": "차량 8방향 (방향별 인식)",
    "S01_거리스윕_사람6명": "사람 6명 · 거리별",
    "S02_거리스윕_차량3대": "차량 3대 · 거리별",
    "S03_사람차량_혼합": "사람·차량 혼합",
    "S05_클래스갤러리_승용차6종": "승용차 6종 갤러리",
    "S07_사람방향_앞옆뒤": "사람 방향 (앞·옆·뒤)",
    "S08_사람횡단": "사람 횡단",
    "S01_제자리_서있기": "제자리 서 있기",
    "S02_돌아다니기": "돌아다니기",
    "S03_쪼그려앉기": "쪼그려 앉기",
    "S04_자유이동_엇갈림": "자유 이동 · 엇갈림",
    "S05_일렬로_서기": "일렬로 서기",
    "S06_흩어지기": "흩어지기",
    "S07_한곳에_모이기": "한곳에 모이기",
    "S08_빈운동장": "빈 운동장 (물체 없음)",
    "S09_근접통과_2명_나란히걷기": "근접 통과 (주의 → 경고 → 주의)",
}


def _first_run(scenario):
    runs = sorted({m.parent.parent if m.parent.name == "bag" else m.parent
                   for m in scenario.rglob("metadata.yaml")})
    return runs[0] if runs else None


def scene_catalog():
    """[(group title, [DemoBag, ...]), ...]; unreadable folders skipped."""
    curated = {}
    for b in DEMO_BAGS:
        curated.setdefault(Path(b.path).parent, b)
    groups = []
    for title, root in SCENE_GROUPS:
        bags = []
        try:
            scenarios = sorted(p for p in root.iterdir()
                               if p.is_dir() and p.name[:1] == "S")
        except OSError:
            scenarios = []
        for sc in scenarios:
            if sc in curated:
                b = curated[sc]
                if sc.name in SCENE_TITLES:     # shorter inside its group
                    b = DemoBag(SCENE_TITLES[sc.name], b.note, b.path)
                bags.append(b)
                continue
            run = _first_run(sc)
            if run is None:
                continue
            name = sc.name.split("_", 1)[1] if "_" in sc.name else sc.name
            bags.append(DemoBag(SCENE_TITLES.get(sc.name,
                                                 name.replace("_", " ")),
                                sc.name.split("_", 1)[-1].replace("_", " "),
                                run))
        if bags:
            groups.append((title, bags))
    return groups


LEVEL_STYLE = {   # background, text colour (risk hues = the overlay band)
    "IDLE": ("#0d0d0d", "#ffffff"),
    "PREP": ("#0d0d0d", "#76b900"),
    "NORMAL": ("#1e8e3e", "#ffffff"),
    "CAUTION": ("#f2b705", "#111111"),
    "WARNING": ("#d93025", "#ffffff"),
    "FAULT": ("#6b2fa3", "#ffffff"),
}
LEVEL_BORDER = {"IDLE": "#2e2e2e", "PREP": "#76b900"}   # others: none
ACCENT = "#76b900"
SHOW_BANNER = False  # the right panel shows the risk level instead
BANNER_H = 84 if SHOW_BANNER else 0   # risk banner above RViz (px)
WATCHED_TOPICS = ("/point_cloud_A", "/livox/points", "/lidar/objects",
                  "/risk/state", "/rgb", "/fusion/objects")

# Engineering-documentation look on a black canvas: one accent (#76b900),
# 2 px corners, 1 px hairlines (#2e2e2e / #5e5e5e) instead of shadows or
# cards, weight-driven type hierarchy, green corner square as the only
# ornament. Font: Pretendard. The risk level keeps the overlay band hues
# (the audience sees both).
STYLE = """
QWidget { font-family: 'Pretendard'; font-size: 20px; color: #ffffff; }
QScrollArea, QWidget#inner { border: none; background: #111111; }
QFrame#chapter, QFrame#body { background: #111111; border: none; }
QFrame#chapter QLabel, QFrame#body QLabel, QFrame#body QCheckBox {
    background: transparent; border: none; }
QLabel#eyebrow { color: #76b900; font-size: 16px; font-weight: bold; }
QLabel#h1 { color: #ffffff; font-size: 31px; font-weight: bold; }
QFrame#corner { background: #76b900; border: none; border-radius: 1px; }
QFrame#card { background: transparent; border: none; }
QLabel#time { color: #ffffff; font-size: 20px; font-weight: bold; }
QLabel#caption { color: #898989; font-size: 14px; font-weight: bold; }
QLabel#status { font-size: 18px; font-weight: bold; padding: 9px 12px;
                border-radius: 2px; }
QFrame#rule { background: #2e2e2e; border: none; }
QLabel#section { color: #ffffff; font-size: 17px; font-weight: bold; }
QLabel#field { color: #a7a7a7; font-size: 18px; }
QLabel#hint { color: #898989; font-size: 17px; }
QListWidget { background: transparent; border: none; outline: none; }
QListWidget QScrollBar:vertical { background: transparent; width: 6px;
                                  margin: 0px; border: none; }
QListWidget QScrollBar::handle:vertical { background: #3a3a3a;
                                          border-radius: 3px; min-height: 40px; }
QListWidget QScrollBar::add-line:vertical,
QListWidget QScrollBar::sub-line:vertical { height: 0px; }
QListWidget QScrollBar::add-page:vertical,
QListWidget QScrollBar::sub-page:vertical { background: transparent; }
QListWidget::item { height: 52px; padding-left: 10px; color: #d9d9d9;
                    border: none; border-bottom: 1px solid #1f1f1f; }
QListWidget::item:hover { background: #111111; color: #ffffff; }
QListWidget::item:selected { background: #1a1a1a; color: #ffffff;
                             font-weight: bold; }
QListWidget::item:disabled { color: #5e5e5e; }
QListWidget::item:selected:disabled { background: #111111; color: #a7a7a7; }
QPushButton { background: transparent; color: #ffffff;
              border: 1px solid #5e5e5e; border-radius: 2px;
              padding: 0px 14px; min-height: 46px; font-size: 18px;
              font-weight: bold; }
QPushButton:hover { border-color: #ffffff; }
QPushButton:pressed { background: #1a1a1a; }
QPushButton#start { background: #76b900; color: #000000; border: none;
                    font-size: 22px; min-height: 60px; }
QPushButton#start:hover { background: #84c800; }
QPushButton#start:pressed { background: #5a8d00; }
QPushButton#stop { background: transparent; color: #ffffff;
                   border: 1px solid #ffffff; font-size: 22px;
                   min-height: 58px; }
QPushButton#stop:pressed { background: #1a1a1a; }
QPushButton:disabled, QPushButton#start:disabled,
QPushButton#stop:disabled { background: #111111; color: #5e5e5e;
                            border: 1px solid #1f1f1f; }
QProgressBar { background: #1f1f1f; border: none; border-radius: 0px;
               min-height: 4px; max-height: 4px; }
QProgressBar::chunk { background: #76b900; }
QToolButton { border: none; background: transparent; color: #ffffff;
              font-size: 17px; font-weight: bold; padding: 12px 0px; }
QToolButton:hover { color: #76b900; }
QToolButton:checked { color: #76b900; }
QPlainTextEdit { background: #0d0d0d; color: #a7a7a7;
                 border: 1px solid #1f1f1f; border-radius: 2px;
                 padding: 6px; font-family: monospace; font-size: 14px;
                 selection-background-color: #76b900;
                 selection-color: #000000; }
QComboBox, QDoubleSpinBox { background: #000000; color: #ffffff;
                            border: 1px solid #5e5e5e; border-radius: 2px;
                            padding: 0px 12px; min-height: 46px;
                            selection-background-color: #76b900;
                            selection-color: #000000; }
QComboBox:hover, QDoubleSpinBox:hover { border-color: #ffffff; }
QComboBox:focus, QDoubleSpinBox:focus { border: 2px solid #76b900; }
QComboBox:disabled, QDoubleSpinBox:disabled { color: #5e5e5e;
                                              background: #0d0d0d;
                                              border-color: #1f1f1f; }
QComboBox::drop-down { subcontrol-origin: border;
                       subcontrol-position: center right; width: 30px;
                       border: none; }
QComboBox QAbstractItemView { background: #0d0d0d; color: #ffffff;
                              border: 1px solid #5e5e5e; outline: none;
                              padding: 2px;
                              selection-background-color: #76b900;
                              selection-color: #000000; }
QDoubleSpinBox { padding: 0px; }   /* the -/+ buttons take the sides */
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; width: 38px; border: none;
    background: transparent; }
QDoubleSpinBox::up-button { subcontrol-position: center right;
                            border-left: 1px solid #2e2e2e; }
QDoubleSpinBox::down-button { subcontrol-position: center left;
                              border-right: 1px solid #2e2e2e; }
QDoubleSpinBox::up-button:hover,
QDoubleSpinBox::down-button:hover { background: #1a1a1a; }
QCheckBox { spacing: 12px; min-height: 32px; color: #ffffff; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 2px;
                       border: 1px solid #5e5e5e; background: #000000; }
QCheckBox::indicator:hover { border-color: #ffffff; }
QCheckBox::indicator:checked { border-color: #76b900; background: #76b900; }
QCheckBox::indicator:disabled { border-color: #2e2e2e;
                                background: #0d0d0d; }
QCheckBox::indicator:checked:disabled { border-color: #3d5c00;
                                        background: #3d5c00; }
QCheckBox:disabled { color: #5e5e5e; }
QScrollBar:vertical { background: transparent; width: 6px; margin: 0px; }
QScrollBar:horizontal { background: transparent; height: 6px; margin: 0px; }
QScrollBar::handle { background: #2e2e2e; border-radius: 1px; }
QScrollBar::handle:hover { background: #5e5e5e; }
QScrollBar::handle:vertical { min-height: 32px; }
QScrollBar::handle:horizontal { min-width: 32px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0px; height: 0px;
                                             border: none; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QToolTip { background: #1a1a1a; color: #ffffff; border: 1px solid #5e5e5e;
           padding: 6px 10px; }
"""
STATUS_CHIP = {   # status line: background, left marker colour
    "idle": ("#0d0d0d", "#5e5e5e"), "busy": ("#0d0d0d", "#ffffff"),
    "run": ("#0d0d0d", "#76b900"), "warn": ("#1f1500", "#ef9100"),
    "error": ("#240808", "#ff5a5a")}


def _line_icon(path, draw, colour, size=(20, 20)):
    """Draw one thin line icon into a PNG file (2x for sharp edges)."""
    from PyQt5.QtGui import QColor, QImage, QPainter, QPen
    img = QImage(size[0], size[1], QImage.Format_ARGB32)
    img.fill(0)
    paint = QPainter(img)
    paint.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(colour), 2.6)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    paint.setPen(pen)
    draw(paint)
    paint.end()
    return img.save(str(path))


def icon_style(folder):
    """Style-sheet rules for the spin box (-/+), combo box (chevron) and
    check box (tick) icons. Qt style sheets take images only from files,
    so they are drawn into folder (a temporary directory). Returns "" if
    that fails: the controls then show without the small icons."""
    from PyQt5.QtCore import QLineF, QPointF
    shapes = {
        "minus": lambda p: p.drawLine(QLineF(4, 10, 16, 10)),
        "plus": lambda p: (p.drawLine(QLineF(4, 10, 16, 10)),
                           p.drawLine(QLineF(10, 4, 10, 16))),
        "chevron": lambda p: p.drawPolyline(QPointF(4, 7), QPointF(10, 13),
                                            QPointF(16, 7)),
        "tick": lambda p: p.drawPolyline(QPointF(4.5, 10.5),
                                         QPointF(8.5, 14.5),
                                         QPointF(15.5, 6)),
    }
    colours = {"on": "#ffffff", "off": "#5e5e5e", "white": "#000000"}
    f = Path(folder)
    try:
        for name, draw in shapes.items():
            for tone, colour in colours.items():
                if not _line_icon(f / f"{name}_{tone}.png", draw, colour):
                    return ""
    except Exception:   # purely cosmetic
        return ""
    u = f.as_posix()
    return f"""
QDoubleSpinBox::up-arrow {{ image: url({u}/plus_on.png);
                            width: 10px; height: 10px; }}
QDoubleSpinBox::down-arrow {{ image: url({u}/minus_on.png);
                              width: 10px; height: 10px; }}
QDoubleSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:off {{
    image: url({u}/plus_off.png); }}
QDoubleSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:off {{
    image: url({u}/minus_off.png); }}
QComboBox::down-arrow {{ image: url({u}/chevron_on.png);
                         width: 10px; height: 10px; }}
QComboBox::down-arrow:disabled {{ image: url({u}/chevron_off.png); }}
QCheckBox::indicator:checked {{ image: url({u}/tick_white.png); }}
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
    packed: Path = None   # compressed SSD copy to unpack into bag_dir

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


def ssd_copy(bag_dir):
    """The SSD copy of bag_dir if it is complete (same file names and sizes),
    else None."""
    try:
        local = SSD_BAGS / Path(bag_dir).relative_to(DATA)
        src = {p.name: p.stat().st_size for p in Path(bag_dir).iterdir()
               if p.is_file()}
        dst = {p.name: p.stat().st_size for p in local.iterdir()
               if p.is_file()}
    except (ValueError, OSError):
        return None
    return local if src and src == dst else None


def packed_copy(bag_dir):
    """The compressed SSD copy of bag_dir if complete (manifest names and
    sizes = the original's, every .zst present), else None."""
    try:
        local = SSD_BAGS / Path(bag_dir).relative_to(DATA)
        man = json.loads((local / MANIFEST).read_text())["files"]
        src = {p.name: p.stat().st_size for p in Path(bag_dir).iterdir()
               if p.is_file()}
    except (ValueError, OSError, KeyError, json.JSONDecodeError):
        return None
    if not src or src != {n: f["size"] for n, f in man.items()}:
        return None
    if not all((local / (n + ".zst")).is_file() for n in man):
        return None
    return local


def read_bag_info(path):
    bag_dir = _find_bag_dir(path)
    packed = None
    if ssd_copy(bag_dir) is None:
        packed = packed_copy(bag_dir)
    bag_dir = ssd_copy(bag_dir) or bag_dir   # play from the SSD copy if any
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
    info = BagInfo(Path(path), bag_dir, every, sum(p.stat().st_size
                                                   for p in every),
                   guess_dataset(path, topics), lidar, first_ns, last_ns, rate)
    if packed is not None:   # info read from the original, play from RAM
        info.packed = packed
        info.bag_dir = RAM_BAGS / packed.relative_to(SSD_BAGS)
    return info


def prewarm_camera():
    """Read the camera program's libraries and model once in the background
    (lowest CPU and disk priority) so the first start after a boot does not
    wait for the disk (12/10: camera ready 10 s after launch on the first
    run, 3 s after). Only fills the page cache; nothing is changed."""
    site = CAMERA_PYTHON.parent.parent / "lib"
    model = Path.home() / "capstone_rt" / \
        "yolo26s_capstone_v3_20261129_openvino960"
    # the packages the detector imports (not the unused CUDA/triton libs)
    pkgs = ("torch", "torchvision", "torchvision.libs", "openvino", "cv2",
            "opencv_python.libs", "numpy", "numpy.libs", "ultralytics")
    roots = [str(d / k) for d in sorted(site.glob("python3*/site-packages"))
             for k in pkgs if (d / k).is_dir()]
    roots += [str(model)] if model.is_dir() else []
    if not roots:
        return
    script = ('find "$@" \\( -name "*.so*" -o -name "*.bin" -o -name "*.xml" '
              '\\) -type f -size +100k -exec cat {} + > /dev/null 2>&1')
    try:
        subprocess.Popen(["nice", "-n", "19", "ionice", "-c", "3", "sh", "-c",
                          script, "prewarm"] + roots,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    except OSError:
        pass


class Unpack(QThread):
    """Preread for a compressed SSD copy: unpack every file into RAM
    (bag.bag_dir under /dev/shm), same signals as Preread. Other scenes'
    RAM copies are removed first; an already unpacked scene is reused."""
    progress = pyqtSignal(float, float)
    done = pyqtSignal(bool, str, float)

    def __init__(self, bag):
        super().__init__()
        self.bag = bag
        self.cancel = False

    def run(self):
        start = time.monotonic()
        try:
            ok = self._unpack(start)
        except Exception as exc:
            self.done.emit(False, f"bag 압축을 풀지 못했습니다: {exc}",
                           time.monotonic() - start)
            return
        self.done.emit(ok, "", time.monotonic() - start)

    def _unpack(self, start):
        import shutil
        dst, src = self.bag.bag_dir, self.bag.packed
        man = json.loads((src / MANIFEST).read_text())["files"]
        clear_ram_bags(keep=dst)
        dst.mkdir(parents=True, exist_ok=True)
        total = sum(f["size"] for f in man.values()) or 1
        need = sum(f["size"] for n, f in man.items()
                   if not _same_size(dst / n, f["size"]))
        if need > shutil.disk_usage(RAM_BAGS).free:
            raise OSError("메모리(/dev/shm) 공간이 부족합니다")
        got, last_emit = 0, 0.0
        for name, f in sorted(man.items()):
            out = dst / name
            if _same_size(out, f["size"]):
                got += f["size"]
                continue
            part = dst / (name + ".partial")
            proc = subprocess.Popen(["zstd", "-q", "-d", "-f",
                                     str(src / (name + ".zst")),
                                     "-o", str(part)],
                                    stderr=subprocess.PIPE)
            while proc.poll() is None:
                if self.cancel:
                    proc.kill()
                    proc.wait()
                    part.unlink(missing_ok=True)
                    return False
                time.sleep(0.1)
                now = time.monotonic()
                if now - last_emit > 0.25:
                    last_emit = now
                    cur = got + (part.stat().st_size if part.exists() else 0)
                    speed = cur / max(now - start, 1e-3)
                    self.progress.emit(cur / total,
                                       (total - cur) / max(speed, 1))
            if proc.returncode != 0 or not _same_size(part, f["size"]):
                part.unlink(missing_ok=True)
                raise OSError(proc.stderr.read().decode(errors="replace")
                              .strip() or f"{name}: 크기가 다릅니다")
            part.rename(out)
            got += f["size"]
        return not self.cancel


def _same_size(path, size):
    try:
        return path.stat().st_size == size
    except OSError:
        return False


def clear_ram_bags(keep=None):
    """Remove this window's unpacked scenes from RAM (all, or all but keep),
    and the folders of windows that are no longer running."""
    import shutil
    if RAM_ROOT.is_dir():
        for d in RAM_ROOT.iterdir():
            if d.is_dir() and d.name.isdigit() and d != RAM_BAGS \
                    and not Path(f"/proc/{d.name}").exists():
                shutil.rmtree(d, ignore_errors=True)
            elif d.is_dir() and not d.name.isdigit():   # before 12/10 layout
                shutil.rmtree(d, ignore_errors=True)
    if not RAM_BAGS.is_dir():
        return
    for d in sorted(RAM_BAGS.rglob("*"), key=lambda p: -len(p.parts)):
        if d.is_dir() and (d / "metadata.yaml").exists() or (
                d.is_dir() and any(d.glob("*.partial"))):
            if keep is None or d != keep:
                shutil.rmtree(d, ignore_errors=True)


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
            pubs = [p for p in self.node.get_publishers_info_by_topic(topic)
                    if p.node_name != "crane_demo_window"]   # loading feed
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
def dock_state(width, height, image_width, dock_name=IMAGE_DOCK):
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
        image = QDockWidget(dock_name)
        image.setObjectName(dock_name)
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


# 3D view for the audience: boxes, the crane-front line and one short label
# per object ("forklift 4.8m": class in English, distance from the crane
# front). The level text over the front line is off: the level is in the
# banner. Real recordings have no fusion, so the risk labels (near objects
# only) carry the distance there.
MARKER_NAMESPACES = {
    "/fusion/markers": {"fusion_box": True, "fusion_label": True},
    "/risk/markers": {"risk_boundary": False, "risk_zone": True,
                      "risk_level": False,
                      "risk_object": True, "risk_object_label": False},
}
# 3D view from the camera, so it matches the video next to it: FPS view on
# the camera frame (follows it when the crane moves), looking along the
# camera's optical axis in world (from the bags' /tf_static; the same in
# every scene of a dataset; camera_A looks along its -z, x right, y up).
# (frame, yaw, pitch, height above ground, horizontal FOV of the camera)
CAMERA_VIEW = {False: ("camera_A", 0.013, 0.513, 5.45, 90.5),      # sim
               True: ("camera_link", -0.043, 0.493, 2.85, 70.6)}   # real
RVIZ_VFOV = 45.0     # RViz 3D view, fixed
# the 3D view shows this many times the video's width (user 12/10: objects
# looked too big at 1.0, the view was too close)
VIEW_ZOOM_OUT = 2.56   # 12/10: 1.6, then once more by the same step
STAGGER_S = 1.0      # launch stagger_s (see the launch file)


def camera_view(real, aspect):
    """FPS view dict. RViz cannot change its field of view, so the eye moves
    back along the same axis until the view is as wide as the video where
    the axis meets the ground."""
    frame, yaw, pitch, height, hfov = CAMERA_VIEW[bool(real)]
    axis = height / math.sin(pitch)            # to the ground along the axis
    rviz_h = math.atan(math.tan(math.radians(RVIZ_VFOV) / 2) * aspect)
    back = axis * max(0.0, VIEW_ZOOM_OUT * math.tan(math.radians(hfov) / 2)
                      / math.tan(rviz_h) - 1.0)
    fx = math.cos(pitch) * math.cos(yaw)
    fy = math.cos(pitch) * math.sin(yaw)
    fz = -math.sin(pitch)
    return {"Class": "rviz_default_plugins/FPS", "Name": "Current View",
            "Near Clip Distance": 0.01, "Invert Z Axis": False,
            "Position": {"X": round(-fx * back, 3), "Y": round(-fy * back, 3),
                         "Z": round(-fz * back, 3)},
            "Pitch": pitch, "Yaw": yaw, "Target Frame": frame,
            "Value": "FPS (rviz_default_plugins)"}


def clean_3d(vm, real=False, aspect=1.0, view_real=None):
    """real: no fusion labels (risk labels instead); view_real: which
    camera the 3D view copies (default = real)."""
    for d in vm["Displays"]:
        topic = (d.get("Topic") or {}).get("Value")
        if d["Class"].endswith("/MarkerArray") and topic in MARKER_NAMESPACES:
            d["Namespaces"] = dict(MARKER_NAMESPACES[topic])
            if real and topic == "/risk/markers":   # no fusion labels there
                d["Namespaces"]["risk_object_label"] = True
    vm["Views"]["Current"] = camera_view(real if view_real is None
                                         else view_real, aspect)


def write_rviz_config(path, x, y, width, height, real, real_video=False,
                      fused=False):
    """real_video: the real recording's raw camera (/rgb) is played, show it
    in the image dock (no detections drawn on it)."""
    cfg = yaml.safe_load(RVIZ_TEMPLATE.read_text())
    vm = cfg["Visualization Manager"]
    image_width = None
    dock_name = IMAGE_DOCK
    if not real or fused:   # recognition result in the image
        for d in vm["Displays"]:
            if d["Class"].endswith("/Image") and d.get("Name") == IMAGE_DOCK:
                d["Name"] = dock_name = SIM_IMAGE_DOCK
    if real:
        # Real recording: no crane frame and no camera overlay. View from
        # behind the sensor (world origin) towards the virtual front (x=2).
        images = [d for d in vm["Displays"] if d["Class"].endswith("/Image")]
        if not fused:
            vm["Displays"] = [d for d in vm["Displays"]
                              if not d["Class"].endswith("/Image")]
        else:                  # camera + fusion on: like the simulation
            image_width = int(width * 0.5)
        if real_video and images and not fused:
            raw = images[0]
            raw["Name"] = dock_name = REAL_IMAGE_DOCK
            raw["Topic"]["Value"] = "/rgb"
            vm["Displays"].append(raw)
            image_width = int(width * 0.5)
        for d in vm["Displays"]:   # background cloud: off in the template
            if d.get("Name", "").startswith("Preprocessed"):
                d["Enabled"] = d["Value"] = True
        # no fusion on real data, so /fusion/markers stays empty: show the
        # LiDAR object boxes instead (labels come from /risk/markers)
        fusion = [d for d in vm["Displays"]
                  if (d.get("Topic") or {}).get("Value") == "/fusion/markers"]
        if fusion and not fused:
            boxes = copy.deepcopy(fusion[0])
            boxes["Name"] = "LiDAR objects (/lidar/objects/markers)"
            boxes["Topic"]["Value"] = "/lidar/objects/markers"
            boxes["Namespaces"] = {"object_box": True, "object_label": False,
                                   "object_velocity": False}
            vm["Displays"][vm["Displays"].index(fusion[0])] = boxes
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
    view_w = width - (image_width or 0)
    clean_3d(vm, real and not fused, max(0.3, view_w / max(1, height - 150)),
             view_real=real)
    cfg["Window Geometry"] = {
        "Displays": {"collapsed": False},
        **({dock_name: {"collapsed": False}} if image_width else {}),
        "Height": height, "Width": width, "X": x, "Y": y,
        "Hide Left Dock": False, "Hide Right Dock": True,
        "QMainWindow State": dock_state(width, height, image_width,
                                        dock_name),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Written by demo/crane_demo.py for one run "
                    "(template: config/rviz/crane_demo.rviz)\n"
                    + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))


# ---- window ----------------------------------------------------------------
def window_width(area):
    return max(420, min(600, int(area.width() * 0.27)))


def scene_icon():
    """Thin line 'clip' icon for the scene list (grey; white when the
    row is selected)."""
    from PyQt5.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
    from PyQt5.QtCore import QPointF, QRectF
    icon = QIcon()
    for mode, colour in ((QIcon.Normal, "#5e5e5e"), (QIcon.Selected, "#76b900"),
                         (QIcon.Disabled, "#3a3a3a")):
        pix = QPixmap(36, 36)
        pix.fill(Qt.transparent)
        paint = QPainter(pix)
        paint.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(colour), 2.6)
        pen.setJoinStyle(Qt.RoundJoin)
        paint.setPen(pen)
        paint.drawRoundedRect(QRectF(4, 7, 28, 22), 1.5, 1.5)
        paint.drawPolygon(QPolygonF([QPointF(15, 13), QPointF(15, 23),
                                     QPointF(23, 18)]))
        paint.end()
        icon.addPixmap(pix, mode)
    return icon


class RiskBanner(QWidget):
    """The risk level in one place above RViz (camera and 3D view): a strip
    the width of the RViz window. Mirrors the window's level panel
    (show_level); shown while a run is on screen."""

    def __init__(self, parent):
        super().__init__(parent, Qt.Tool | Qt.FramelessWindowHint
                         | Qt.WindowStaysOnTopHint
                         | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setWindowTitle("위험 단계")
        self.setObjectName("banner")
        self.setStyleSheet(
            "QWidget#banner { background: #000000; "
            "border-bottom: 1px solid #2e2e2e; }"
            "QLabel { background: transparent; color: #ffffff; }"
            "QLabel#beyebrow { color: #76b900; font-size: 12px; "
            "font-weight: bold; }"
            "QFrame#bcorner { background: #76b900; border-radius: 1px; }")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 24, 0)
        lay.setSpacing(28)
        self.block = QLabel(alignment=Qt.AlignCenter)
        self.block.setMinimumWidth(240)
        self.detail = QLabel(alignment=Qt.AlignLeft | Qt.AlignVCenter)
        tag = QVBoxLayout()
        tag.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(8)
        corner = QFrame(objectName="bcorner")
        corner.setFixedSize(10, 10)
        row.addWidget(corner, alignment=Qt.AlignVCenter)
        row.addWidget(QLabel("RISK LEVEL", objectName="beyebrow"))
        tag.addStretch(1)
        tag.addLayout(row)
        self.scene = QLabel(objectName="beyebrow")
        self.scene.setStyleSheet("color: #a7a7a7; font-weight: normal;")
        tag.addWidget(self.scene, alignment=Qt.AlignRight)
        tag.addStretch(1)
        lay.addWidget(self.block)
        lay.addWidget(self.detail, 1)
        lay.addLayout(tag)

    def set_level(self, key, title, detail):
        bg, fg = LEVEL_STYLE[key]
        border = LEVEL_BORDER.get(key)
        if border:          # IDLE / PREP: dark block, accent outline
            style = (f"background: {bg}; color: {fg}; "
                     f"border-right: 3px solid {border};")
        else:
            style = f"background: {bg}; color: {fg};"
        self.block.setStyleSheet(style + " font-size: 40px; "
                                 "font-weight: bold; padding: 0px 28px;")
        self.block.setText(title)
        self.detail.setText(f"<span style='font-size:26px; "
                            f"font-weight:bold'>{detail}</span>")

    def set_scene(self, text):
        self.scene.setText(text)


def rule():
    """Decorative 1 px hairline (section and fold headers)."""
    line = QFrame(objectName="rule")
    line.setFixedHeight(1)
    return line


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
        lay.setSpacing(0)
        lay.addWidget(rule())
        lay.addWidget(self.button, alignment=Qt.AlignLeft)
        lay.addWidget(body)
        lay.addSpacing(4)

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
        self.finished_threads = []   # see on_preread_done
        self.closing = False
        self.run_record = None     # what happened in the current run
        self.records = []
        self.setWindowTitle("골리앗 크레인 상황인식")
        self.banner = RiskBanner(self)    # risk level above RViz
        self.loading = LoadingFeed(getattr(ros, "node", None), self)
        self.icon_dir = QTemporaryDir()   # arrow images for the style sheet
        self.setStyleSheet(STYLE + (icon_style(self.icon_dir.path())
                                    if self.icon_dir.isValid() else ""))
        self._build()
        ros.state.connect(self.on_state)
        prewarm_camera()
        if self.first_scene_row is not None:   # the usual first demo scene
            self.bag_list.setCurrentRow(self.first_scene_row)
        else:
            self.select_row(0)
        self.set_idle_level()
        self.status_text("idle", "준비됨")

    # ---- layout ---------------------------------------------------------------
    def _build(self):
        # start screen: crane animation on the left, the controls on the
        # right; while a run plays only the controls (right edge, RViz in
        # the rest of the screen). See set_landing().
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.hero = HeroView()
        outer.addWidget(self.hero, 1)
        scroll = QScrollArea(widgetResizable=True)
        self.side = scroll
        self.landing = None
        outer.addWidget(scroll)
        inner = QWidget(objectName="inner")
        scroll.setWidget(inner)
        page = QVBoxLayout(inner)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)
        chapter = QFrame(objectName="chapter")
        root = QVBoxLayout(chapter)       # top panel: title, risk, progress
        root.setContentsMargins(20, 22, 20, 20)
        root.setSpacing(0)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        corner = QFrame(objectName="corner")
        corner.setFixedSize(12, 12)
        title_row.addWidget(corner, alignment=Qt.AlignVCenter)
        eyebrow = QLabel("CRANE SAFETY  ·  상황인식 시연", objectName="eyebrow")
        title_row.addWidget(eyebrow)
        title_row.addStretch(1)
        root.addLayout(title_row)
        root.addSpacing(8)
        h1 = QLabel("골리앗 크레인 상황인식", objectName="h1")
        root.addWidget(h1)
        root.addSpacing(18)
        # the title is on the start screen; the panel keeps the same
        # content (and size) in every phase, so nothing jumps on start
        for w in (corner, eyebrow, h1):
            w.hide()

        # the risk level: the hero, takes all spare height of the column
        self.level_box = QFrame()
        lv = QVBoxLayout(self.level_box)
        lv.setContentsMargins(16, 16, 16, 16)
        lv.setSpacing(8)
        self.level_label = QLabel(alignment=Qt.AlignCenter)
        self.level_detail = QLabel(alignment=Qt.AlignCenter, wordWrap=True)
        lv.addStretch(1)
        lv.addWidget(self.level_label)
        lv.addWidget(self.level_detail)
        lv.addStretch(1)
        self.hero_height = (
            176 if QApplication.primaryScreen().availableGeometry().height()
            > 900 else 136)
        root.addWidget(self.level_box, 1)
        root.addSpacing(16)

        card = QFrame(objectName="card")  # progress: caption, time, bar
        prog = QVBoxLayout(card)
        prog.setContentsMargins(0, 0, 0, 0)
        prog.setSpacing(8)
        self.progress = QProgressBar(textVisible=False, maximum=1000)
        self.time_label = QLabel("0:00 / 0:00", objectName="time")
        times = QHBoxLayout()
        times.addWidget(QLabel("PLAYBACK", objectName="caption"),
                        alignment=Qt.AlignBottom)
        times.addStretch(1)
        times.addWidget(self.time_label)
        prog.addLayout(times)
        prog.addWidget(self.progress)
        root.addWidget(card)
        root.addSpacing(10)
        self.status = QLabel(wordWrap=True, objectName="status")
        self.status.setMinimumHeight(40)
        self.status.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        root.addWidget(self.status)
        page.addWidget(chapter, 1)

        def section(text):
            return QLabel(text, objectName="section")

        body = QFrame(objectName="body")
        page.addWidget(body)  # takes the spare height while no risk is shown
        self.page_layout = page
        root = QVBoxLayout(body)          # lower panel: scene, start, settings
        root.setContentsMargins(20, 6, 20, 16)
        root.setSpacing(0)
        root.addWidget(rule())
        root.addSpacing(16)
        root.addWidget(QLabel("SCENES", objectName="caption"))
        root.addSpacing(8)
        self.bag_list = QListWidget()
        clip = scene_icon()
        first_demo = None
        for group, bags in scene_catalog():
            head = QListWidgetItem(group)
            head.setFlags(Qt.NoItemFlags)      # a caption, not a scene
            head.setData(KIND_ROLE, "header")
            self.bag_list.addItem(head)
            for bag, kind in zip(bags, kinds_for(
                    [f"{group} {b.title}" for b in bags])):
                self._add_scene(clip, bag, kind)
                if Path(bag.path) == Path(DEMO_BAGS[0].path):
                    first_demo = self.bag_list.count() - 1
        self.first_scene_row = first_demo
        self.bag_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.bag_list.setSpacing(0)
        self.bag_list.setIconSize(QSize(18, 18))
        # selected scene = a tab cut out of the panel (scene_list.py)
        self.bag_list.setItemDelegate(SceneDelegate(self.bag_list))
        self.bag_list.setMouseTracking(True)
        self.bag_list.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.bag_list.currentItemChanged.connect(self.on_select)
        root.addWidget(self.bag_list, 1)   # takes the spare height, scrolls
        root.addSpacing(12)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.open_btn = QPushButton("다른 bag 폴더 열기…")
        self.open_btn.clicked.connect(self.open_folder)
        self.dataset_combo = QComboBox()
        self.dataset_combo.addItem("자동", "")
        for ds in DATASETS.values():
            self.dataset_combo.addItem(ds.label, ds.key)
        self.dataset_combo.setToolTip("bag을 고르면 자동으로 정해집니다. "
                                      "맞지 않을 때만 바꾸세요.")
        self.dataset_combo.currentIndexChanged.connect(self.apply_defaults)
        self.dataset_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.dataset_combo.setMinimumContentsLength(3)
        # not in the panel any more (12/10): every scene is in the list and
        # the data kind comes from the bag; the widgets stay for the logic
        self.bag_label = QLabel(objectName="hint", wordWrap=True)
        root.addWidget(self.bag_label)

        root.addSpacing(24)
        root.addWidget(QLabel("RUN", objectName="caption"))
        root.addSpacing(10)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.start_btn = CraneStartButton("▶  시작", objectName="start")
        self.start_btn.radius = 2   # same 2 px corners as the other buttons
        self.stop_btn = QPushButton("■  정지", objectName="stop")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        buttons.addWidget(self.start_btn, 2)
        buttons.addWidget(self.stop_btn, 1)
        root.addLayout(buttons)
        root.addSpacing(16)

        adv = QWidget()
        form = QFormLayout(adv)
        form.setContentsMargins(0, 4, 0, 12)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(4)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.rate = QDoubleSpinBox(decimals=2, minimum=0.1, maximum=10.0,
                                   singleStep=0.1)
        self.rate.setAlignment(Qt.AlignCenter)
        self.rate.setMinimumWidth(152)
        self.rate_note = QLabel(objectName="hint")
        rate_row = QHBoxLayout()
        rate_row.setSpacing(12)
        rate_row.addWidget(self.rate)
        rate_row.addWidget(self.rate_note, 1)
        form.addRow(QLabel("재생 배속", objectName="field"), rate_row)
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
            form.addRow(box)         # full width: fits a 360 px column
        self.adv_note = QLabel(objectName="hint", wordWrap=True)
        form.addRow(self.adv_note)
        # advanced settings and the log view are not shown (defaults
        # apply; the log still goes to the log file)
        self._hidden = [Collapsible("고급 설정", adv)]
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(4000)
        self.log.setMinimumHeight(180)
        self._hidden.append(Collapsible("로그 보기", self.log))
        # The scene list reaches the panel's left edge (its selected tab
        # opens into the page); everything else keeps the 20 px inset.
        root.setContentsMargins(0, 6, 20, 16)
        for i in range(root.count()):
            it = root.itemAt(i)
            w, lay = it.widget(), it.layout()
            if lay is not None:
                m = lay.contentsMargins()
                lay.setContentsMargins(20, m.top(), m.right(), m.bottom())
            elif w is not None and w is not self.bag_list:
                holder = QWidget()
                hl = QHBoxLayout(holder)
                hl.setContentsMargins(20, 0, 0, 0)
                hl.setSpacing(0)
                root.replaceWidget(w, holder)
                hl.addWidget(w)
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

    def camera_allowed(self):
        """Camera recognition and fusion: always in the simulation; on real
        data when its images can be played (SSD / RAM copy, real_video)."""
        return self.bag is not None and (not self.is_real()
                                         or self.real_video())

    def _camera_toggled(self, on):
        self.fusion.setEnabled(on and self.camera_allowed())
        if not on:
            self.fusion.setChecked(False)

    # ---- display -------------------------------------------------------------
    def show_level(self, key, title, detail=""):
        bg, fg = LEVEL_STYLE[key]
        border = LEVEL_BORDER.get(key)
        # A risk level (NORMAL..FAULT) is the hero: a big block of the band
        # colour taking all spare height. IDLE / PREP are only a slim bar
        # (left marker, small type) so the column looks calm between runs.
        hero = border is None
        lv = self.level_box.layout()
        if hero:
            lv.setDirection(QVBoxLayout.TopToBottom)
            lv.setContentsMargins(20, 20, 20, 20)
            lv.setSpacing(8)
            for i, k in enumerate((1, 0, 0, 1)):
                lv.setStretch(i, k)
            # the big signal is the banner above RViz; here a fixed block
            self.level_box.setFixedHeight(self.hero_height)
            align = Qt.AlignCenter
            self.level_box.setStyleSheet(
                f"QFrame {{ background: {bg}; border-radius: 2px; "
                "border: none; }"
                f"QLabel {{ background: transparent; color: {fg}; "
                "border: none; }")
            size = 72 if len(title) <= 2 else 48
            title_html = (f"<span style='font-size:{size}px; "
                          f"font-weight:bold'>{title}</span>")
            detail_html = (f"<span style='font-size:22px; "
                           f"font-weight:bold'>{detail}</span>")
        else:
            lv.setDirection(QVBoxLayout.LeftToRight)
            lv.setContentsMargins(20, 0, 20, 0)
            lv.setSpacing(14)
            for i, k in enumerate((0, 0, 1, 0)):
                lv.setStretch(i, k)
            self.level_box.setFixedHeight(76)
            align = Qt.AlignLeft | Qt.AlignVCenter
            self.level_box.setStyleSheet(
                f"QFrame {{ background: {bg}; border-radius: 2px; "
                f"border: 1px solid {border}; }}"
                f"QLabel {{ background: transparent; color: {fg}; "
                "border: none; }")
            title_html = (f"<span style='font-size:24px; "
                          f"font-weight:bold'>{title}</span>")
            dim = "#a7a7a7" if key == "IDLE" else fg
            detail_html = (f"<span style='font-size:18px; color:{dim}'>"
                           f"{detail}</span>")
        self.level_label.setAlignment(align)
        self.level_detail.setAlignment(align)
        self.banner.set_level(key, title, detail)
        self.page_layout.setStretch(0, 0)
        self.page_layout.setStretch(1, 1)
        self.level_label.setText(title_html)
        self.level_detail.setText(detail_html)
        self.level_key = key

    def set_idle_level(self, detail="장면을 고르고 시작을 누르세요"):
        self.show_level("IDLE", "대기", detail)

    def status_text(self, kind, text):
        color = {"idle": "#a7a7a7", "busy": "#ffffff", "run": ACCENT,
                 "warn": "#ef9100", "error": "#ff5a5a"}[kind]
        bg, mark = STATUS_CHIP[kind]
        self.status.setStyleSheet(f"background: {bg};")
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

    def set_landing(self, on):
        """Start screen (whole screen, crane animation + controls) or the
        run layout (controls only, right edge; RViz in the rest)."""
        if on == self.landing:
            return
        self.landing = on
        area = self.screen().availableGeometry()
        frame_w = self.frameGeometry().width() - self.geometry().width()
        frame_h = self.frameGeometry().height() - self.geometry().height()
        width = window_width(area)
        # The panel keeps its width in both layouts and sits at the right
        # edge: if a window manager refuses the resize below (GNOME keeps a
        # window it auto-maximized at start), the panel still shows whole.
        self.side.setFixedWidth(width)
        self.layout().setAlignment(self.side, Qt.AlignRight)
        if self.windowState() & (Qt.WindowMaximized | Qt.WindowFullScreen):
            self.setWindowState(Qt.WindowNoState)   # else resize is ignored
        if on:
            self.hero.show()
            self.setGeometry(area.left() + frame_w // 2,
                             area.top() + frame_h - frame_w // 2,
                             area.width() - frame_w, area.height() - frame_h)
        else:
            self.hero.stop()          # no CPU for the animation while running
            self.hero.hide()
            self.layout().activate()   # drop the start screen's min width
            self.setGeometry(area.right() + 1 - width - frame_w // 2,
                             area.top() + frame_h - frame_w // 2, width,
                             area.height() - frame_h)

    def resume_hero(self):
        """hero.start() once no RViz of ours is left (checked every 0.5 s)."""
        if self.phase != "idle" or self.closing or not self.landing:
            return
        try:
            left = subprocess.run(["pgrep", "-u", str(os.getuid()), "-x",
                                   "rviz2"], capture_output=True,
                                  timeout=2).returncode == 0
        except (OSError, subprocess.SubprocessError):
            left = False
        if left:
            QTimer.singleShot(500, self.resume_hero)
        else:
            self.hero.start()

    def update_buttons(self):
        idle = self.phase == "idle"
        # the panel stays where it is; on the left the crane picture stays
        # (still while preparing) until RViz takes its place
        self.set_landing(not self.closing and self.phase in
                         ("idle", "preread", "launching"))
        if self.phase in ("idle", "stopping"):
            self.loading.stop()
        # The crane animation stops the moment 시작 is pressed and plays
        # again only once RViz and every node of the run have exited
        # (user 12/10: no animation next to the recognition programs).
        if idle and not self.closing:
            self.resume_hero()
        else:
            self.hero.stop()
        self.start_btn.setEnabled(idle and self.bag is not None)
        # the crane yard plays in the button while preparing (only until
        # the run starts; user 12/10: keep this one)
        self.start_btn.set_busy(self.phase in ("preread", "launching"))
        self.banner.setVisible(
            SHOW_BANNER and self.phase in ("launching", "running", "stopping")
            and self.rviz.isChecked() and not self.closing)
        self.stop_btn.setEnabled(not idle and self.phase != "stopping")
        for w in self.busy_widgets:
            w.setEnabled(idle)

    # ---- selection -----------------------------------------------------------
    def _add_scene(self, icon, bag, kind):
        item = QListWidgetItem(icon, bag.title)
        item.setData(KIND_ROLE, kind)
        item.setData(Qt.UserRole, bag.path)
        item.setData(Qt.UserRole + 1, bag.note)
        item.setToolTip(f"{bag.note}\n{bag.path}")
        self.bag_list.addItem(item)
        return item

    def scene_rows(self):
        return [i for i in range(self.bag_list.count())
                if self.bag_list.item(i).flags() & Qt.ItemIsSelectable]

    def select_row(self, row):
        """row = n-th scene (captions not counted)."""
        rows = self.scene_rows()
        self.bag_list.setCurrentRow(rows[row])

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
            self.bag_label.setText(f"<span style='color:#ff5a5a'>{exc}</span>")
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
        cam = self.camera_allowed()
        self.camera.setEnabled(cam)
        self.camera.setChecked(cam)
        self.fusion.setChecked(cam)
        self.fusion.setEnabled(cam)
        if not real:
            self.adv_note.setText("")
        elif cam:       # SSD/RAM copy: camera recognition + fusion too
            self.adv_note.setText("실측 데이터도 카메라 인식·퓨전을 켭니다.")
        else:
            self.adv_note.setText("실측 데이터는 LiDAR만 실행합니다 "
                                  "(카메라·퓨전·영상 표시 끔).")
        auto = "bag에서 자동으로 정함" if not self.dataset_combo.currentData() \
            else "직접 고름"
        what = (f"데이터: {ds.label} ({auto})" if ds else
                "<span style='color:#ff5a5a'>데이터 종류를 알 수 없습니다. "
                "오른쪽 '데이터'에서 골라 주세요.</span>")
        item = self.bag_list.currentItem()
        note = item.data(Qt.UserRole + 1) if item is not None else None
        self.hero.set_scene(item.text() if item is not None else "", note)
        self.bag_label.setText(
            (f"<span style='color:#e6e6e6'>{note}</span><br>" if note else "")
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
        self.preread = (Unpack(self.bag) if self.bag.packed is not None
                        else Preread(self.bag.files))
        self.preread.progress.connect(self.on_preread_progress)
        self.preread.done.connect(self.on_preread_done)
        self.preread.start()

    def on_preread_progress(self, frac, left):
        self.status.setText(
            f"<span style='color:#ffffff'>◌ 준비 중: 데이터 미리 읽는 중 "
            f"({frac * 100:.0f}%, 약 {fmt_time(left)} 남음)</span>")

    def on_preread_done(self, ok, error, seconds):
        # done is emitted from run(): the thread may still be finishing.
        # Keep the object until it has (dropping the last reference to a
        # running QThread aborts the process: seen 12/10 after a 109 s
        # USB read).
        old = self.preread
        self.preread = None
        if isinstance(old, QThread) and not old.isFinished():
            self.finished_threads.append(old)
            old.finished.connect(
                lambda t=old: self.finished_threads.remove(t)
                if t in self.finished_threads else None)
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
        # 실측: camera + fusion when its images can be played (SSD/RAM copy)
        camera = self.camera.isChecked() and (not real or self.real_video())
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
            # clean: short Korean labels, no debug text; the risk level is
            # shown once, in the banner above RViz, not in the image too
            overlay = ["stabilize:=true", "clean:=true", "risk_band:=false"]
            if self.overlay_draw_log:      # test hook
                overlay.append(f"draw_log:={self.overlay_draw_log}")
            args += [f"fusion_overrides:=max_wait_s:={FUSION_MAX_WAIT_S:g}",
                     "overlay_overrides:=" + " ".join(overlay)]
        args.append("risk_overrides:=short_labels:=true")  # 3D: "person 4.5m"
        play_args = ["-d", f"{PLAY_DELAY_S:g}"]
        real_video = real and self.real_video()
        if real:
            topics = REAL_LAUNCH_ARGS[0]
            if real_video:
                topics += f" {REAL_IMAGE_TOPIC} {REAL_INFO_TOPIC}"
            args += [topics] + REAL_LAUNCH_ARGS[1:3]
            play_args += REAL_LAUNCH_ARGS[3].split(":=", 1)[1].split()
            if camera:
                args += [f"camera_python:={CAMERA_PYTHON}",
                         "bag_delay_s:=15.0"]
            else:
                args.append("bag_delay_s:=8.0")
        elif camera:
            args += [f"camera_python:={CAMERA_PYTHON}", "bag_delay_s:=15.0"]
        if loop:
            play_args.append("--loop")
        args.append("bag_play_args:=" + " ".join(play_args))
        # playback starts once the nodes are ready (see on_line), the
        # bag_delay_s above is only the longest wait (12/10: the camera
        # model is ready 3-10 s after launch, the fixed wait was 15 s)
        RUNTIME.mkdir(parents=True, exist_ok=True)
        for old in RUNTIME.glob("bag_ready_*"):
            old.unlink(missing_ok=True)
        self.ready_file = RUNTIME / f"bag_ready_{self.session}"
        self.ready_wait_camera = camera
        self.ready_t0 = None
        args.append(f"bag_ready_file:={self.ready_file}")
        # one program after another, not all in the same second: the NUC
        # reset itself three times on 12/10 exactly when ~12 programs (two
        # of them starting on the GPU) were launched at once
        args.append(f"stagger_s:={STAGGER_S:g}")
        if self.rviz.isChecked():
            cfg = RUNTIME / "crane_safety_demo.rviz"
            self.layout_windows(cfg, real, real_video, fusion)
            args += ["rviz:=true", f"rviz_config:={cfg}"]
            if RVIZ_GPU.is_file() and os.access("/dev/dri/renderD128",
                                                 os.R_OK | os.W_OK):
                args.append(f"rviz_prefix:={RVIZ_GPU}")
        return ["ros2", "launch", str(REPO / "launch" / "crane_safety.launch.py")
                ] + args

    def real_video(self):
        """Play the real recording's camera images too, only from the SSD
        copy: from the USB disk, reading the images made the player fall
        behind and lose 1-4 scans per bag (tools/run_real_bags.sh). From the
        SSD all 523 scans of the near-pass bag arrived, same risk levels as
        without images (2026-12-10)."""
        if self.bag.packed is not None:     # unpacked into RAM: faster still
            return True
        try:
            self.bag.bag_dir.relative_to(SSD_BAGS)
            return True
        except ValueError:
            return False

    def layout_windows(self, cfg, real, real_video=False, fused=False):
        """RViz (and the risk banner) in the screen left of the panel; the
        window itself is placed by set_landing()."""
        area = self.screen().availableGeometry()
        frame_w = self.frameGeometry().width() - self.geometry().width()
        frame_h = self.frameGeometry().height() - self.geometry().height()
        width = window_width(area)
        rviz_w = area.width() - width - frame_w
        # risk banner on top of the RViz area, RViz below it
        self.banner.setGeometry(area.left(), area.top(), rviz_w,
                                max(1, BANNER_H))
        if self.bag is not None:
            self.banner.set_scene(self.bag_list.currentItem().text()
                                  if self.bag_list.currentItem() else "")
        write_rviz_config(cfg, area.left(), area.top() + BANNER_H,
                          rviz_w, area.height() - frame_h - BANNER_H,
                          real, real_video, fused)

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
        wait = "약 5~10초" if self.camera.isChecked() \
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
        # loading animation in the RViz camera panel until the first frame
        real = self.is_real()
        if self.fusion.isChecked() and self.camera.isChecked():
            topic = "/fusion/overlay"
        else:
            topic = "/rgb" if real and self.real_video() else None
        if topic and self.rviz.isChecked():
            self.loading.start(topic)

    # ---- running ---------------------------------------------------------------
    # RViz starts 5 x STAGGER_S after launch; playback waits for it
    READY_MIN_S = 5.0 * STAGGER_S + 1.5

    def check_ready(self, text=""):
        """Create the ready file (playback starts) once every node is up:
        the camera model has warmed up (when used) and READY_MIN_S passed."""
        f = getattr(self, "ready_file", None)
        if f is None or self.phase != "launching" or f.exists():
            return
        if self.ready_t0 is None:
            self.ready_t0 = time.monotonic()
        if "/rgb -> /camera/detections" in text:
            self.ready_wait_camera = False
        left = self.READY_MIN_S - (time.monotonic() - self.ready_t0)
        if self.ready_wait_camera:
            return
        if left > 0:
            QTimer.singleShot(int(left * 1000) + 50, self.check_ready)
            return
        try:
            f.touch()
            self.write_log("[창] 인식 프로그램 준비됨: 재생 시작")
        except OSError:
            pass               # the launch file plays after bag_delay_s

    def on_line(self, text):
        self.write_log(text)
        self.check_ready(text)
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
            self.banner.hide()
            self.stop_sysrec()
            self.ros.close()
            QApplication.quit()

    # ---- closing -------------------------------------------------------------
    def closeEvent(self, event):
        if self.phase == "idle":
            self.closing = True
            clear_ram_bags()           # unpacked scenes free the RAM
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
    icon = REPO / "demo" / "assets" / "crane_icon.png"
    if icon.exists():
        from PyQt5.QtGui import QIcon
        app.setWindowIcon(QIcon(str(icon)))
    ros = RosWatcher()
    win = DemoWindow(ros, args.log_file, args.overlay_draw_log)
    area = app.primaryScreen().availableGeometry()
    win.setGeometry(area)        # start screen: whole screen (set_landing)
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
