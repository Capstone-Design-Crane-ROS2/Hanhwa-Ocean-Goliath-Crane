"""v3 model release (2026-11-29): YOLO26s v3 + the unchanged LiDAR v2.1 models, so this one release holds every current model.

  set CUDA_VISIBLE_DEVICES=   (CPU only; never share the GPU with a training run)
  set PYTHONPATH=<repo>\\training\\lidar\\pylibs;<repo>\\training\\yolo
  venv\\Scripts\\python.exe tools\\release_v3.py --dry          build release_v3/ and check it
  venv\\Scripts\\python.exe tools\\release_v3.py --upload-built  create the release from release_v3/
  venv\\Scripts\\python.exe tools\\release_v3.py --notes-only    rewrite the body of the existing release (after simreal)

Checks (as release_v2.py): no local path / user name / token in any file (inside zips and .pt archives too); the cleaned
.pt gives the same confident boxes as runs/yolo26s_v3/weights/best.pt; OpenVINO scores within 0.01 of the .pt on the
11/19 real holdout; 23 class names; LiDAR files byte-identical to the v2.1 release. Never prints the token.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_v2 import BAD, scan  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DAY, VER = "20261129", "v3"
OUT = ROOT / "release_v3"
R, TAG = "Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane", f"model-{VER}-{DAY}"
YOLO_PT, YOLO_OV = f"yolo26s_capstone_{VER}_{DAY}.pt", f"yolo26s_capstone_{VER}_{DAY}_openvino960.zip"
L_SRC = ROOT / "release_v2_1"
L_DET, L_CLS = "lidar_det_v2.1_20261126.pt", "lidar_cluster_cls_v2.1_20261126.pt"
LIDAR_SHA = {L_DET: "0a9751a4e093013a03844831d1bafb47625f761c7712e5f1ba4b104235f9b844",
             L_CLS: "71da217c5df6ef67254522f3203db9f566a1f73422ff859f3e1c849719f9e464"}
FILES = ((YOLO_PT, "application/octet-stream"), (YOLO_OV, "application/zip"), (L_DET, "application/octet-stream"),
         (L_CLS, "application/octet-stream"), ("lidar_models.py", "text/x-python"))


def build():
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.metrics import box_iou
    from common import CLASSES
    import eval3
    torch.cuda.is_available = lambda: False  # eval3 picks GPU 0 otherwise; the GPU belongs to the training run
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    src = ROOT / "runs" / "yolo26s_v3" / "weights" / "best.pt"
    subprocess.run([sys.executable, str(ROOT / "tools" / "clean_pt.py"), str(src), str(OUT / YOLO_PT)], check=True)
    ov_dir = Path(YOLO(str(OUT / YOLO_PT)).export(format="openvino", imgsz=960, half=False, device="cpu"))
    meta = ov_dir / "metadata.yaml"
    meta.write_text("\n".join(l for l in meta.read_text(encoding="utf-8").splitlines() if not l.startswith("description:")), encoding="utf-8")
    with zipfile.ZipFile(OUT / YOLO_OV, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ov_dir.iterdir()):
            z.write(f, f"yolo26s_capstone_{VER}_{DAY}_openvino_model/{f.name}")
    shutil.rmtree(ov_dir)
    for f in (L_DET, L_CLS, "lidar_models.py"):
        shutil.copy(L_SRC / f, OUT / f)
    for f, h in LIDAR_SHA.items():
        assert hashlib.sha256((OUT / f).read_bytes()).hexdigest() == h, f
    tmp = OUT / "_ov_check"
    zipfile.ZipFile(OUT / YOLO_OV).extractall(tmp)
    a, b, c = YOLO(str(src)), YOLO(str(OUT / YOLO_PT)), YOLO(str(next(tmp.iterdir())), task="detect")
    assert list(b.names.values()) == CLASSES and list(c.names.values()) == CLASSES

    def strong(r, t=0.35):
        k = r.conf >= t
        return r.xyxy[k].cpu(), r.cls[k].cpu()

    worst, n = 1.0, 0
    files = sorted(glob.glob(str(ROOT / "dataset" / "real_b2" / "holdout" / "images" / "*.jpg")))[::8] + \
        sorted(glob.glob(str(ROOT / "dataset" / "real19" / "holdout" / "images" / "*.jpg")))[::10]
    for f in files:
        im = cv2.imread(f)
        ra = a.predict(im, imgsz=960, conf=0.15, device="cpu", verbose=False)[0].boxes
        rb = b.predict(im, imgsz=960, conf=0.15, device="cpu", verbose=False)[0].boxes
        for (p, pc), (q, qc) in ((strong(ra), strong(rb, 0.15)), (strong(rb), strong(ra, 0.15))):
            for i in range(len(p)):
                iou = box_iou(p[i:i + 1].double(), q.double())[0] if len(q) else torch.zeros(0)
                ok = [float(iou[j]) for j in range(len(q)) if qc[j] == pc[i]]
                best = max(ok) if ok else 0.0
                assert best >= 0.9, (f, best)
                worst = min(worst, best)
        n += 1
    nm = {i: CLASSES.index(x) for i, x in a.names.items()}
    res = {}
    for s in ("holdout_1119_real", "holdout_2nd"):
        fs = sorted(glob.glob(str(ROOT / "dataset" / eval3.SETS[s] / "images" / "*.jpg")))
        res[s] = {k: eval3.evaluate(m, fs, nm) for k, m in (("pt", a), ("openvino", c))}
        print(s, "mAP50 / mAP50-95: pt", res[s]["pt"]["mAP50"], res[s]["pt"]["mAP50_95"],
              "openvino", res[s]["openvino"]["mAP50"], res[s]["openvino"]["mAP50_95"], flush=True)
    r = res["holdout_1119_real"]
    assert abs(r["pt"]["mAP50"] - r["openvino"]["mAP50"]) <= 0.01 and abs(r["pt"]["mAP50_95"] - r["openvino"]["mAP50_95"]) <= 0.01
    json.dump({s: {k: {x: v[x] for x in ("mAP50", "mAP50_95")} for k, v in d.items()} for s, d in res.items()},
              open(ROOT / "results" / "release_v3_parity.json", "w"), indent=1)
    shutil.rmtree(tmp)
    print(f"same confident detections on {n} images (lowest twin IoU {worst:.3f})", flush=True)


def notes():
    y = json.load(open(ROOT / "results" / "eval_v3.json", encoding="utf-8"))
    o, v = y["v2.1"], y["v3"]
    f = lambda x: "-" if x is None else f"{x:.3f}"
    row = lambda name, s: f"| {name} | {f(o[s]['mAP50'])} / {f(o[s]['mAP50_95'])} | **{f(v[s]['mAP50'])} / {f(v[s]['mAP50_95'])}** | {f(v[s]['recall_at_025'])} / {f(v[s]['precision_at_025'])} |"
    sim = ROOT / "results" / "simreal_notes.md"
    body = f"""v3 모델 (2026-11-29). 모델 전용 릴리즈입니다. YOLO26s v3(카메라)와 LiDAR 모델 A/B(v2.1, 변경 없음)가 들어 있습니다.
이전 릴리즈를 모두 대체합니다. 클래스 23종과 파일 형식은 v2.1과 같습니다.

## 바뀐 점 (YOLO)
- 2026-11-19 실측 bag(D435i 1280×720, 13명)의 실제 프레임과, 같은 bag을 Isaac Sim으로 다시 만든 쌍둥이 프레임(sim-to-real)을 학습에 추가했습니다.
- 학습 데이터:
  - 1차 rosbag(10/09): 학습 시나리오 ×11
  - 2차 rosbag(11/22): 학습 시나리오 ×6
  - 11/19 실측: 학습 시나리오 ×3
  - 11/19 Isaac 쌍둥이 ×1
  - 합성 10,132장
- 11/19 분할 (시나리오 단위):

  | 분할 | 시나리오 |
  | --- | --- |
  | 학습 | S01–S05, S08 |
  | 조기 종료 (실제 프레임만) | S09 |
  | 홀드아웃 | S06, S07 |

- 조기 종료는 실제 프레임만 썼습니다. 점수는 1차·2차·11/19 세 출처의 mAP50-95를 따로 계산해 평균한 값이고, 최고 체크포인트를 저장합니다.

## 결과 (홀드아웃: 학습·조기 종료에 쓰지 않음, conf 0.25 / IoU 0.5)
| 세트 | v2.1 mAP50 / 50-95 | v3 mAP50 / 50-95 | v3 재현율 / 정밀도 |
| --- | --- | --- | --- |
{row("11/19 실측 (S06·S07)", "holdout_1119_real")}
{row("11/19 Isaac 쌍둥이 (정확 라벨)", "holdout_1119_isaac_twin")}
{row("1차 홀드아웃 (S7)", "holdout_1st")}
{row("2차 홀드아웃 (S06·S10)", "holdout_2nd")}
{row("Isaac 시험", "vtest_isaac")}

- v2.1이 11/19에서 낮았던 이유는 사람을 놓쳐서가 아니라, 다른 클래스(공기압축기, 드럼 등)로 냈기 때문입니다.
- 11/19 시나리오들은 한 연속 녹화를 나눈 것입니다. 학습 프레임과 3 s 이상 떨어진 홀드아웃 프레임만 쓰면 0.982 / 0.898입니다.
- 11/19 실측 정답은 3개 모델 앙상블의 의사 라벨입니다. 48장을 사람이 확인한 결과 v3 재현율은 약 0.997, 정밀도는 0.98–0.99였습니다.
{sim.read_text(encoding="utf-8") if sim.exists() else ""}
## 파일
- `{YOLO_PT}`: YOLO26s, 23클래스, imgsz 960
- `{YOLO_OV}`: 같은 모델의 OpenVINO 변환본입니다(960, FP32, 고정 960×960 입력). 압축을 풀어 폴더째 `YOLO(폴더)`로 사용합니다.
- `{L_DET}` (B), `{L_CLS}` (A): LiDAR 모델 v2.1입니다(이전 릴리즈와 같은 파일). `lidar_models.py`로 불러옵니다.

## 한계
- 2차 S06의 미니버스 1대를 v3는 `car`로 냅니다. 차량 자체는 찾습니다(클래스 무관 재현율 1.0). OpenVINO는 이 차량 때문에 2차 홀드아웃 mAP50이 0.913입니다.
- 11/19 평가는 같은 광장, 같은 13명입니다. 다른 장소로 일반화되는지는 측정하지 않았습니다.
- 조기 종료는 40 epoch 상한 전에 발동하지 않았습니다(최고 epoch 32).
"""
    for b_ in BAD:
        assert b_.decode() not in body, b_
    (OUT / "notes.md").write_text(body, encoding="utf-8")
    return body


def api():
    import urllib.error
    import urllib.request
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
    return call


def upload(body):
    call = api()
    _, repo = call(f"https://api.github.com/repos/{R}")
    assert call(f"https://api.github.com/repos/{R}/releases/tags/{TAG}")[0] == 404
    assert call(f"https://api.github.com/repos/{R}/git/ref/tags/{TAG}")[0] == 404
    s, rel = call(f"https://api.github.com/repos/{R}/releases", dict(tag_name=TAG, target_commitish=repo["default_branch"],
                  name=f"v3 models (YOLO v3 + LiDAR v2.1) {DAY}", body=body, prerelease=False, draft=False, make_latest="true"))
    print("create", s, rel.get("html_url"), rel.get("message"))
    assert s == 201
    up = rel["upload_url"].split("{")[0]
    for f, ct in FILES:
        s, a = call(up + "?name=" + f, (OUT / f).read_bytes(), "POST", ct)
        print(f, s, a.get("size"), a.get("state"))
        assert s == 201 and a.get("size") == (OUT / f).stat().st_size
    print("RELEASE_DONE", rel.get("html_url"))


def patch_notes(body):
    call = api()
    s, rel = call(f"https://api.github.com/repos/{R}/releases/tags/{TAG}")
    assert s == 200
    s, r = call(f"https://api.github.com/repos/{R}/releases/{rel['id']}", dict(body=body), "PATCH")
    print("notes", s, r.get("html_url"))
    assert s == 200


if __name__ == "__main__":
    if "--upload-built" not in sys.argv and "--notes-only" not in sys.argv:
        build()
    body = notes()
    hits = [h for p in OUT.iterdir() if p.is_file() for h in scan(p)]
    assert not hits, hits
    print("no local path or secret in", sorted(p.name for p in OUT.iterdir()), flush=True)
    if "--upload-built" in sys.argv:
        upload(body)
    elif "--notes-only" in sys.argv:
        patch_notes(body)
