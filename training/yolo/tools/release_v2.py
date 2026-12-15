"""v2 model-only prerelease (tag only, no branch change), same way as release_varied.py / release_lidar.py.

  PYTHONPATH=<repo>\\training\\lidar\\pylibs  venv\\Scripts\\python.exe tools\\release_v2.py [--dry]

1. release_v2/: cleaned YOLO .pt (inference fields only, tools/clean_pt.py), OpenVINO 960 exported FROM the cleaned .pt
   (zipped), LiDAR v2 models (release/v2_local), lidar_models.py, notes.md built from results/eval_v2.json and
   capstone_lidar/results/eval_v2.json.
2. Checks: no local path / user name / token in any file (inside zips and .pt archives too); cleaned .pt and OpenVINO
   give the same boxes as runs/yolo26s_v2/weights/best.pt on the holdout images; 23 class names.
3. Creates the release and uploads (skipped with --dry). Never prints the token.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
# paths: folders of this repository unless set in the environment (see README)
_LIDAR_DIR = os.environ.get("CAPSTONE_LIDAR", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "training", "lidar")))

ROOT = Path(__file__).resolve().parents[1]
LROOT = Path(_LIDAR_DIR)
DAY = "20261126"
VER = "v2.1"
OUT = ROOT / "release_v2_1"
R, TAG = "Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane", f"model-{VER}-{DAY}"
# the local user name and the GitHub login (env GITHUB_LOGIN) are read at run time instead of being written here
LOCAL_NAMES = tuple(x.encode() for x in (os.path.basename(os.path.expanduser("~")), os.environ.get("GITHUB_LOGIN", "")) if x)
BAD = LOCAL_NAMES + (b"Users", b"capstone_yolo", b"capstone_lidar", b"ghp_", b"github_pat", b"C:\\", b"C:/", b"/home/")
YOLO_PT, YOLO_OV = f"yolo26s_capstone_{VER}_{DAY}.pt", f"yolo26s_capstone_{VER}_{DAY}_openvino960.zip"
L_DET, L_CLS = f"lidar_det_{VER}_{DAY}.pt", f"lidar_cluster_cls_{VER}_{DAY}.pt"


def scan(p):
    hits = []
    if zipfile.is_zipfile(p):
        z = zipfile.ZipFile(p)
        for n in z.namelist():
            if "/data/" in n and not n.endswith("data.pkl") and n.endswith(tuple("0123456789")):
                continue  # raw tensor bytes of a torch archive
            d = z.read(n)
            bad = [x for x in BAD if len(x) > 3] if n.endswith(".bin") else BAD  # raw OpenVINO weights: 3-byte patterns occur by chance
            hits += [(p.name, n, b) for b in bad if b in d]
    else:
        d = p.read_bytes()
        hits += [(p.name, "", b) for b in BAD if b in d]
    return hits


def build():
    from ultralytics import YOLO
    sys.path.insert(0, str(ROOT))
    from common import CLASSES
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    src = ROOT / "runs" / os.environ.get("RUN_DIR", "yolo26s_v2") / "weights" / "best.pt"  # override only for a dry run
    subprocess.run([sys.executable, str(ROOT / "tools" / "clean_pt.py"), str(src), str(OUT / YOLO_PT)], check=True)
    ov_dir = Path(YOLO(str(OUT / YOLO_PT)).export(format="openvino", imgsz=960, half=False, device="cpu"))
    meta = ov_dir / "metadata.yaml"
    meta.write_text("\n".join(l for l in meta.read_text(encoding="utf-8").splitlines() if not l.startswith("description:")), encoding="utf-8")
    with zipfile.ZipFile(OUT / YOLO_OV, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ov_dir.iterdir()):
            z.write(f, f"yolo26s_capstone_{VER}_{DAY}_openvino_model/{f.name}")
    shutil.rmtree(ov_dir)
    shutil.copy(LROOT / "release" / os.environ.get("LREL", "v2_local") / "lidar_det_v2_20261125.pt", OUT / L_DET)
    shutil.copy(LROOT / "release" / os.environ.get("LREL", "v2_local") / "lidar_cluster_cls_v2_20261125.pt", OUT / L_CLS)
    shutil.copy(LROOT / "release" / "lidar_models.py", OUT / "lidar_models.py")
    # same predictions: original best.pt vs cleaned .pt vs OpenVINO (unzipped copy in a temp folder)
    tmp = OUT / "_ov_check"
    zipfile.ZipFile(OUT / YOLO_OV).extractall(tmp)
    a, b, c = YOLO(str(src)), YOLO(str(OUT / YOLO_PT)), YOLO(str(next(tmp.iterdir())), task="detect")
    assert list(b.names.values()) == CLASSES and list(c.names.values()) == CLASSES
    from ultralytics.utils.metrics import box_iou
    import torch
    worst, n = 1.0, 0

    def strong(r, t=0.35):
        k = r.conf >= t
        return r.xyxy[k].cpu(), r.cls[k].cpu()

    for f in sorted(glob.glob(str(ROOT / "dataset" / "real_b2" / "holdout" / "images" / "*.jpg")))[::8]:
        im = cv2.imread(f)
        ra = a.predict(im, imgsz=960, conf=0.15, device="cpu", verbose=False)[0].boxes
        for m in (b,):  # cleaned .pt: same letterbox as the original, so box by box
            rb = m.predict(im, imgsz=960, conf=0.15, device="cpu", verbose=False)[0].boxes
            # every box >= 0.35 in one model has a same-class twin (IoU >= 0.9) among the other's boxes >= 0.15
            for (p, pc), (q, qc) in ((strong(ra), strong(rb, 0.15)), (strong(rb), strong(ra, 0.15))):
                for i in range(len(p)):
                    iou = box_iou(p[i:i + 1].double(), q.double())[0] if len(q) else torch.zeros(0)
                    ok = [float(iou[j]) for j in range(len(q)) if qc[j] == pc[i]]
                    best = max(ok) if ok else 0.0
                    assert best >= 0.9, (f, best)
                    worst = min(worst, best)
        n += 1
    # OpenVINO runs a fixed 960x960 input (the .pt a 960x544 letterbox), so compare the scores on the 2nd-release holdout
    import eval2
    files = sorted(glob.glob(str(ROOT / "dataset" / "real_b2" / "holdout" / "images" / "*.jpg")))
    nm = {i: CLASSES.index(x) for i, x in a.names.items()}
    ra_, rc_ = eval2.evaluate(a, files, nm), eval2.evaluate(c, files, nm)
    print("holdout_2nd mAP50 / mAP50-95: pt", ra_["mAP50"], ra_["mAP50_95"], "openvino", rc_["mAP50"], rc_["mAP50_95"], flush=True)
    assert abs(ra_["mAP50"] - rc_["mAP50"]) <= 0.03 and abs(ra_["mAP50_95"] - rc_["mAP50_95"]) <= 0.03
    shutil.rmtree(tmp)
    print(f"same confident detections on {n} images (lowest twin IoU {worst:.3f})", flush=True)


def notes():
    ev = os.environ.get("EVAL_JSON", "eval_v2.json")
    y = json.load(open(ROOT / "results" / ev, encoding="utf-8"))
    l = json.load(open(LROOT / "results" / ev, encoding="utf-8"))
    f = lambda v: "-" if v is None else f"{v:.3f}"
    y1, y2 = y["v1_22cls"], y["v2_23cls"]
    l1, l2 = l["v1"], l["v2"]
    lv = lambda r: r["holdout_2nd"]["per_class"].get("large_vehicle", {}).get("B_found")
    body = f"""v2.1 모델 (2026-11-26). 코드 변경 없음, 모델 전용 릴리즈. YOLO26s(카메라) + LiDAR 모델 A/B.
같은 날 올린 `model-v2-20261126`을 대체합니다 (클래스·파일 형식 동일). v2와 다른 점:
- 이동 카메라 합성 이미지에서 라벨 박스 앞에 서 있던 주차 물체(약 6 % 영역)도 가림 처리
- 2차 조기 종료용 S08에서 학습 bag S04와 같은 자리에 사람이 선 2프레임 제외 (학습-검증 공유 0)

## 바뀐 점
- 클래스 23종: 기존 0-21번 그대로, **22번 `large_vehicle`** 추가 (버스, 소방차, 박스트럭, 덤프트럭, 휠로더, 미니버스)
- 이전에 라벨 없이 넣던 합성 방해 차량에 라벨을 붙임 (세미트럭 에셋은 평판 트럭이라 `truck_empty`, 스쿠터는 `bicycle`, 손으로 끄는 스태커는 클래스 아님)
- 2차 센서 bag(2026-11-22) GT를 학습에 추가하고 증강(모자이크·크기·원근·좌우반전·색, LiDAR는 회전·반전·크기·점 탈락)을 적용, 2차 bag은 4배 반복
- 데이터 분할을 물리적 배치 단위로 다시 나눔 (이전 분할은 S7 홀드아웃이 학습 프레임과 같고 S1a·S1b 홀드아웃이 학습 배치를 돌린 것이었음)
  - 1차: 학습 S2·S4, 조기 종료 S1a·S1b, 홀드아웃 S7
  - 2차: 학습 S01·S02·S04·S05·S07·S09, 조기 종료 S03·S08(S04와 겹치는 2프레임 제외), 홀드아웃 S06(대형 차량, 07번)·S10(크레인 이동)
  - 조기 종료·홀드아웃의 어느 물체도 같은 종류의 학습 물체와 같은 자리에 서 있지 않음 (위에서 본 IoU < 0.3)
- 조기 종료는 실제 프레임만 사용, 최고 체크포인트 저장

## 결과 (홀드아웃, 학습·조기 종료에 쓰지 않음, 이전 모델 → v2)
YOLO (conf 0.25, IoU 0.5)
| 세트 | mAP50 | mAP50-95 | 재현율 | 정밀도 |
| --- | --- | --- | --- | --- |
| 2차 홀드아웃 (S06·S10) | {f(y1['holdout_2nd']['mAP50'])} → **{f(y2['holdout_2nd']['mAP50'])}** | {f(y1['holdout_2nd']['mAP50_95'])} → **{f(y2['holdout_2nd']['mAP50_95'])}** | {f(y1['holdout_2nd']['recall_at_025'])} → **{f(y2['holdout_2nd']['recall_at_025'])}** | {f(y1['holdout_2nd']['precision_at_025'])} → **{f(y2['holdout_2nd']['precision_at_025'])}** |
| 1차 홀드아웃 (S7)* | {f(y1['holdout_1st']['mAP50'])} → {f(y2['holdout_1st']['mAP50'])} | {f(y1['holdout_1st']['mAP50_95'])} → {f(y2['holdout_1st']['mAP50_95'])} | {f(y1['holdout_1st']['recall_at_025'])} → {f(y2['holdout_1st']['recall_at_025'])} | {f(y1['holdout_1st']['precision_at_025'])} → {f(y2['holdout_1st']['precision_at_025'])} |

- 2차 S06 대형 차량 18개: 클래스 무관 재현율 {f(y1['holdout_2nd']['large_vehicle_any_class_recall'])} → **{f(y2['holdout_2nd']['large_vehicle_any_class_recall'])}**, `large_vehicle` AP50 {f(y2['holdout_2nd']['per_class_ap50'].get('large_vehicle'))}
- \\* 이전 모델은 S7의 앞부분 프레임으로 학습해서 1차 홀드아웃 수치가 부풀려져 있음

LiDAR 검출기 B (중심 1 m 이내 mAP)
| 세트 | 이전 → v2 |
| --- | --- |
| 2차 홀드아웃 | {f(l1['holdout_2nd']['all']['B_mAP_1m'])} → **{f(l2['holdout_2nd']['all']['B_mAP_1m'])}** (대형 차량 찾음 {f(lv(l1))} → **{f(lv(l2))}**) |
| 1차 홀드아웃 (S7)* | {f(l1['holdout_1st']['all']['B_mAP_1m'])} → {f(l2['holdout_1st']['all']['B_mAP_1m'])} |

## 파일
- `{YOLO_PT}`: YOLO26s, 23클래스, imgsz 960
- `{YOLO_OV}`: 같은 모델의 OpenVINO (960, FP32). 압축을 풀어 폴더째 `YOLO(폴더)`로 사용
- `{L_DET}` (B), `{L_CLS}` (A): LiDAR 모델, `lidar_models.py`로 불러옴 (클래스 목록은 파일 안에 저장됨, 23종 + 배경)

## 한계
- 모든 데이터가 시뮬레이터 데이터이며 실제 센서로는 시험하지 않음
- 미니버스는 `car`로 나올 때가 있음, 구급차는 LiDAR가 트럭으로 볼 때가 있음
- 조기 종료용 실제 프레임은 88장으로 적고, 2차 홀드아웃의 대형 차량 결과는 S06의 정지 장면 6프레임에 나오는 같은 차량 3대(버스·소방차·미니버스, 박스 18개)에 기반함
- 가려진 물체는 라벨을 붙이지 않는 규칙이라, 다른 물체 틈으로 일부 보이는 주차 물체는 라벨 없이 남음
"""
    for b in BAD:
        assert b.decode() not in body, b
    (OUT / "notes.md").write_text(body, encoding="utf-8")
    return body


def upload(body):
    out = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n", capture_output=True, text=True).stdout
    tok = dict(line.split("=", 1) for line in out.splitlines() if "=" in line).get("password")
    assert tok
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
    s, rel = call(f"https://api.github.com/repos/{R}/releases", dict(tag_name=TAG, target_commitish=repo["default_branch"],
                  name=f"v2 models (23 classes, large_vehicle) {DAY}", body=body, prerelease=True, draft=False, make_latest="false"))
    print("create", s, rel.get("html_url"), rel.get("message"))
    assert s == 201
    up = rel["upload_url"].split("{")[0]
    for f, ct in ((YOLO_PT, "application/octet-stream"), (YOLO_OV, "application/zip"), (L_DET, "application/octet-stream"),
                  (L_CLS, "application/octet-stream"), ("lidar_models.py", "text/x-python")):
        s, a = call(up + "?name=" + f, (OUT / f).read_bytes(), "POST", ct)
        print(f, s, a.get("size"), a.get("state"), a.get("browser_download_url"))
        assert s == 201
    print("RELEASE_DONE", rel.get("html_url"))


if __name__ == "__main__":
    if "--upload-built" not in sys.argv:  # --upload-built: release_v2/ was built and checked by a --dry run just before
        build()
    body = notes()
    hits = [h for p in OUT.iterdir() if p.is_file() for h in scan(p)]
    assert not hits, hits
    print("no local path or secret in", sorted(p.name for p in OUT.iterdir()), flush=True)
    if "--dry" not in sys.argv and "RUN_DIR" not in os.environ:
        upload(body)
