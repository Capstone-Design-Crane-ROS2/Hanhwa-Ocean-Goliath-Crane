"""Checks the cleaned model, then creates the model-only prerelease. Never prints the token."""
import glob
import json
import os
import subprocess
import urllib.error
import urllib.request
import zipfile

import cv2
import numpy as np
from ultralytics import YOLO

P = "release_model/yolo26s_capstone_varied_20261104.pt"
SRC = "runs/yolo26s_real_synth_v/weights/best.pt"
# the local user name and the GitHub login (env GITHUB_LOGIN) are read at run time instead of being written here
LOCAL_NAMES = tuple(x.encode() for x in (os.path.basename(os.path.expanduser("~")), os.environ.get("GITHUB_LOGIN", "")) if x)
z = zipfile.ZipFile(P)
hits = []
for n in z.namelist():
    if "/data/" in n and not n.endswith("data.pkl"):
        continue
    d = z.read(n)
    hits += [(n, p) for p in (LOCAL_NAMES + (b"Users", b"capstone_yolo", b"ghp_", b"github_pat", b"C:\\")) if p in d]
assert not hits, hits
a, c = YOLO(SRC), YOLO(P)
assert len(c.names) == 22
same = []
for f in sorted(glob.glob("dataset/real/holdout/images/*.jpg"))[::10]:
    im = cv2.imread(f)
    x = a.predict(im, imgsz=960, device=0, verbose=False)[0].boxes
    y = c.predict(im, imgsz=960, device=0, verbose=False)[0].boxes
    same.append(len(x) == len(y) and bool(np.allclose(x.xyxy.cpu(), y.xyxy.cpu(), atol=1.0)))
print("no local paths; same predictions", same)
assert all(same)

out = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n", capture_output=True, text=True).stdout
tok = dict(line.split("=", 1) for line in out.splitlines() if "=" in line).get("password")
assert tok
R, TAG = "Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane", "model-yolo26s-varied-20261104"
H = {"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json", "User-Agent": "capstone-release"}


def call(u, data=None, method=None, ctype="application/json"):
    b = json.dumps(data).encode() if isinstance(data, dict) else data
    h = dict(H)
    if b is not None:
        h["Content-Type"] = ctype
    try:
        with urllib.request.urlopen(urllib.request.Request(u, data=b, headers=h, method=method)) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


_, repo = call(f"https://api.github.com/repos/{R}")
assert call(f"https://api.github.com/repos/{R}/releases/tags/{TAG}")[0] == 404
assert call(f"https://api.github.com/repos/{R}/git/ref/tags/{TAG}")[0] == 404
body = ("YOLO26s 다양화 모델 (22 클래스, imgsz 960). 코드 변경 없음, 모델 전용 릴리즈.\n\n"
        "- 학습: 원본 + Isaac Sim 합성 12000장 (날씨, 시각, 카메라 각도·위치·렌즈 다양화 포함)\n"
        "- 원본 홀드아웃 63장: mAP50 0.995, mAP50-95 0.943 (기존 모델 0.944)\n"
        "- Isaac 전용 시험 300장: mAP50-95 0.890 (기존 모델 0.607). 같은 생성기로 학습해 유리한 시험이며 실제 정확도가 아님\n"
        "- 원본 평가는 학습과 같은 현장이라 새 현장 성능을 보장하지 않음\n\n"
        "`rt_yolo_lidar_fast.py`: ROS 2 실시간 YOLO+LiDAR 확인 노드")
s, rel = call(f"https://api.github.com/repos/{R}/releases", dict(tag_name=TAG, target_commitish=repo["default_branch"], name="YOLO26s varied model 2026-11-04", body=body, prerelease=True, draft=False, make_latest="false"))
print("create", s, rel.get("html_url"), rel.get("message"))
assert s == 201
up = rel["upload_url"].split("{")[0]
for f, ct, path in (("yolo26s_capstone_varied_20261104.pt", "application/octet-stream", P), ("rt_yolo_lidar_fast.py", "text/x-python", "release_model/rt_yolo_lidar_fast.py")):
    s, a_ = call(up + "?name=" + f, open(path, "rb").read(), "POST", ct)
    print(f, s, a_.get("size"), a_.get("state"), a_.get("browser_download_url"))
