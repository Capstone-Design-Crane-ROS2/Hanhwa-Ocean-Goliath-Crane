# training/lidar — LiDAR 학습 모델 (군집 분류기 A, 3D 검출기 B)

팀 LiDAR 전처리(`lidar/`: ROI → voxel 0.2 m → TF 기반 RANSAC 지면 제거 → 높이 −1~10 m → 유클리드 군집 0.6 m) 결과 위에 올리는 학습 모델 두 개를 만든 코드입니다.

- **모델 A (`train_cls.py`)**: 팀 군집 하나하나를 22종(v2부터 23종) 중 하나 또는 배경으로 분류하는 PointNet. 박스는 팀 군집 그대로입니다.
- **모델 B (`train_det.py`, `det_lib.py`)**: 지면을 뺀 점군 전체에서 물체의 종류·중심·크기·방향을 내는 CenterPoint 방식 3D 검출기(조감도 ±56 m, 0.25 m 격자, 출력 0.5 m).
- 학습 데이터는 YOLO와 같은 프레임·같은 분할을 씁니다(원본 bag + Isaac Sim 합성). 조기 종료는 원본 tune 프레임만 봅니다.
- 이 폴더에는 **코드만** 있습니다. 점군, 전처리 결과, 학습 결과, 가중치, 로그는 `.gitignore`로 막혀 있습니다. 개인 PC 경로는 저장소 기준 경로와 환경 변수로 바꿨고, 그 외 동작은 원본과 같습니다.

## 공개 모델 (GitHub 릴리스)

| 태그 | LiDAR 파일 | 비고 |
|---|---|---|
| [`model-lidar-20261108`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-lidar-20261108) | `lidar_cluster_cls_20261108.pt`(A), `lidar_det_20261108.pt`(B), `lidar_models.py` | v1, 22클래스. `tools/make_release.py` + `tools/release_lidar.py` |
| [`model-v2-20261126`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v2-20261126) | `lidar_cluster_cls_v2_20261126.pt`, `lidar_det_v2_20261126.pt` | v2.1로 대체됨 |
| [`model-v2.1-20261126`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v2.1-20261126) | `lidar_cluster_cls_v2.1_20261126.pt`, `lidar_det_v2.1_20261126.pt`, `lidar_models.py` | 23클래스(`large_vehicle`). YOLO v2.1과 함께 `training/yolo/tools/release_v2.py`로 공개 |
| [`model-v3-20261129`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v3-20261129) | v2.1과 같은 LiDAR 파일 | YOLO v3와 함께 묶은 최신 릴리스(LiDAR 모델 변경 없음) |

추론만 할 때는 릴리스의 `lidar_models.py`(= 이 폴더의 `release/lidar_models.py`)만 있으면 됩니다. numpy와 torch만 쓰고 CPU로 돌아갑니다.

```python
import lidar_models as LM
cls = LM.ClusterClassifier("lidar_cluster_cls_20261108.pt")
names, probs = cls([world[o.point_indices] for o in objects], sensor_xy)   # 군집마다 클래스 이름 또는 "background"
det = LM.Detector("lidar_det_20261108.pt")
boxes = det(world, sensor_xy, score=0.3)   # 행: class id, score, x, y, z, l, w, h, yaw (기준 좌표계)
```

## 주요 수치 (출처 그대로)

v1, [`release/notes.md`](release/notes.md) (원본 홀드아웃 63프레임, 물체 265개, 학습에 쓰지 않음):

| | 팀 방식 (학습 없음) | A. 팀 군집 + 분류기 | B. 3D 검출기 |
|---|---|---|---|
| 종류까지 맞힘 | 종류 모름 | 96.2 % | 94.3 % |
| 3D 박스 IoU ≥ 0.5 | 37.7 % | 37.7 % (팀 박스 그대로) | 83.8 % |
| 프레임당 잘못된 후보 | 16.7 | 1.6 | 2.6 |

- B의 mAP(중심 1 m 이내) 0.912, CPU 속도(개발 PC 16스레드) A 5 ms, B 170 ms / 프레임(같은 파일).
- 원본 평가는 학습과 같은 현장이라 새 현장 성능을 보장하지 않습니다(같은 파일).

v2.1, `training/yolo/results/README_v2.md`의 LiDAR 검출기 B(중심 1 m 이내 mAP, 이전 → v2): 2차 홀드아웃 0.492 → 1.000, 1차 홀드아웃(S7) 1.000 → 0.981, Isaac 시험 0.863 → 0.922.

## 환경

YOLO 학습과 같은 가상환경(`training/yolo/venv`)을 씁니다.

| 항목 | 버전 (원래 PC에서 확인) |
|---|---|
| Python | 3.12.4 |
| torch | 2.11.0+cu128 |
| numpy | 2.5.4 |
| scipy, shapely | 1.18.1, 2.2.0. `pip install --target training/lidar/pylibs scipy shapely`로 설치하고 `PYTHONPATH=pylibs`로만 씁니다 |
| Isaac Sim (합성 LiDAR 생성) | 4.2.0.2, conda 환경 `env_isaacsim42` |

- Isaac 파이썬에는 `PYTHONPATH=pylibs`를 주지 않습니다(그 scipy가 `omni.isaac.core` import를 깨뜨립니다). `run_after_render.sh`는 학습용 파이썬에만 이 경로를 줍니다.
- 팀 전처리 코드는 기본으로 이 저장소의 `lidar/`에서 가져옵니다. 모델은 `main` 6663463 시점의 코드로 학습했으므로, 똑같이 재현하려면 그 커밋을 따로 꺼내 `TEAM_LIDAR_DIR`로 지정합니다.
  ```bash
  git worktree add ../team_lidar_6663463 6663463
  export TEAM_LIDAR_DIR=$(pwd)/../team_lidar_6663463/lidar
  ```

## 경로 설정

| 환경 변수 | 기본값 | 쓰는 곳 |
|---|---|---|
| `CAPSTONE_YOLO` | `<repo>/training/yolo` | `common.py`(클래스, bag 읽기), `b2_data.py`, `exclude_v2.txt`, 학습용 venv |
| `CAPSTONE_ISAAC` | `<repo>/simulation/isaac` | 합성 LiDAR 생성(`gen_lidar.py`), 2차 bag 읽기 |
| `CAPSTONE_LIDAR` | `<repo>/training/lidar` | 셸 스크립트 |
| `TEAM_LIDAR_DIR` | `<repo>/lidar` | 팀 전처리·군집 함수(`lcommon.py`) |
| `SRC_DIR` | 없음 | v2: `prep_synth.py`가 YOLO 쪽 합성 데이터(`training/yolo/dataset`)를 읽을 때 |
| `V2`, `OUT_DIR`, `CACHE_DIR`, `EPOCHS`, `WORKERS` | 없음 | v2 데이터·출력 폴더·epoch 상한 |
| `GITHUB_LOGIN` | 없음 | 릴리스 검사에서 찾을 GitHub 로그인 이름(선택) |

원본 bag 위치는 `training/yolo`(`CAPSTONE_BAGS_1ST`)와 `simulation/isaac`(`CAPSTONE_BAGS_2ND`) 설정을 따릅니다.

## 파이프라인

`training/lidar`에서 실행합니다. `PY=../yolo/venv/Scripts/python.exe`, `ISAAC_PY=~/anaconda3/envs/env_isaacsim42/python.exe`로 둡니다.

### v1 (2026-11-08, 22클래스)

1. 합성 LiDAR 생성기를 YOLO 생성기에서 다시 만듭니다. 배치·날씨·리그 난수가 같아서 YOLO 합성 이미지와 같은 장면이 나옵니다.
   ```bash
   $PY tools/make_gen_lidar.py          # training/yolo/gen_synth.py → gen_lidar.py (LiDAR 항상 켬, 이미지 저장 안 함)
   ```
2. 합성 LiDAR 생성 → 전처리 → 두 모델 학습 → 평가를 한 번에 돌립니다.
   ```bash
   ./run_after_render.sh                # run_gen_synth.sh(synth 6000, 청크 4개) + synth_v 6000(seed 11) + vtest 300(seed 99)
                                        # → prep_synth.py → train_cls.py & train_det.py → eval_all.py
   ```
   원본 bag 쪽 전처리는 따로 한 번 돌립니다.
   ```bash
   PYTHONPATH=pylibs $PY prep_real.py   # data/prep/real/{train,tune,holdout} (YOLO build_real.py와 같은 프레임·분할)
   ```
3. 분류기만 다시 돌릴 때(첫 실행이 epoch 18에서 점 탈락 증강 문제로 멈춰 수정 후 재실행):
   ```bash
   ./run_cls_eval.sh
   ```
4. 릴리스:
   ```bash
   PYTHONPATH=pylibs $PY tools/make_release.py   # release/*.pt, 로컬 경로·토큰 검사, lidar_models.py가 학습 코드와 같은 출력인지 확인
   $PY tools/release_lidar.py                     # model-lidar-20261108 (release/notes.md가 본문)
   ```

### v2 / v2.1 (2026-11-25~26, 23클래스)

v2는 YOLO와 한 파이프라인으로 돌렸습니다(`training/yolo/run_v2_final.sh`). LiDAR 부분만 적으면 다음과 같습니다.

```bash
export PYTHONPATH=pylibs
V2=1 $PY prep_real.py                                  # data/prep/real_v2 (1차 S7 전체 홀드아웃)
CUDA_VISIBLE_DEVICES= $PY prep_b2.py                   # data/prep/b2 (2차 bag, 분할은 training/yolo/b2_data.py)
SRC_DIR=../yolo/dataset CUDA_VISIBLE_DEVICES= $PY prep_synth.py synth2/train synth2_v/train synth2_v/vtest
V2=1 OUT_DIR=runs/cls_v2 CACHE_DIR=data/cls_cache_v2 $PY train_cls.py
V2=1 OUT_DIR=runs/det_v2 $PY train_det.py
$PY tools/make_v2_local.py                             # release/v2_local/*.pt (로컬 사용, 학습 모델과 같은 출력 확인)
$PY eval_v2.py                                         # v1과 v2를 같은 v2 프레임으로 평가 → results/eval_v2.json
```

공개는 `training/yolo/tools/release_v2.py`(v2.1), `release_v3.py`(v3 릴리스에 같은 파일)가 합니다.

### 학습 설정 (코드 기준)

| | 모델 A `train_cls.py` | 모델 B `train_det.py` |
|---|---|---|
| 학습 데이터 | 원본 train ×8 (+ v2: 2차 ×4) + Isaac 합성 + Isaac 다양화 | 같음 |
| 조기 종료 기준 | 원본 tune의 macro F1 | 원본 tune의 중심 1 m mAP |
| epoch 상한 / patience / 최소 epoch | 40 / 8 / 상한의 절반 | 24 / 5 / 상한의 절반 |
| 최적화 | AdamW + OneCycle(최대 2e-3), 배치 256 | AdamW + OneCycle(최대 2e-3), 배치 8 |
| 증강 | 군집 중심 기준 무작위 회전, 0.95–1.05 크기, 지터, 점 탈락 | 무작위 회전, 반전, 0.95–1.05 크기, 점 탈락 |
| 저장 | `runs/cls*/best.pt` (최고 tune 점수) | `runs/det*/best.pt` |

## 입력과 출력

| 단계 | 입력 | 출력 (모두 git 제외) |
|---|---|---|
| `gen_lidar.py` | Isaac 실사 장면(`simulation/isaac`) | `data/<synth|synth_v>/<split>/{labels,lidar,meta}` |
| `prep_real.py` | 1차 원본 bag | `data/prep/real*/<split>/*.npz` |
| `prep_b2.py` | 2차 원본 bag, Isaac 장면 파일 | `data/prep/b2/<split>/*.npz` |
| `prep_synth.py` | `data/` 또는 `SRC_DIR`의 합성 LiDAR + meta | `data/prep/<set>/<split>/*.npz` |
| `train_cls.py`, `train_det.py` | `data/prep` | `runs/<이름>/best.pt`, 학습 기록 json |
| `eval_all.py`, `eval_v2.py` | `runs`, `data/prep` | `results/eval*.json`, `*_rows.json` |

전처리된 프레임(`.npz`)에는 팀 전처리 후 남은 점(기준 좌표계, z 위·지면 0), GT 박스 꼭짓점, 클래스, 무시 박스가 들어 있습니다.

## 파일 목록

| 파일 | 내용 |
|---|---|
| `lcommon.py` | 공통: 팀 전처리·군집 함수 호출(팀 평가기와 같은 방식), 클래스, 매칭 규칙 |
| `det_lib.py` | 모델 B: 조감도 입력, 네트워크, 타깃, 손실, 디코딩, 3D IoU, 증강 |
| `gen_lidar.py` | Isaac Sim 합성 LiDAR 생성기(`tools/make_gen_lidar.py`가 만든 파일) |
| `prep_real.py` | 1차 원본 bag → 전처리 프레임(YOLO와 같은 프레임·분할) |
| `prep_b2.py` | 2차 bag(한 바퀴 LiDAR) → 전처리 프레임, 라벨 없는 야적장 물체는 무시 박스 |
| `prep_synth.py` | Isaac 합성 LiDAR → 전처리 프레임(프레임마다 센서 자세 다름) |
| `train_cls.py` | 모델 A 학습(PointNet 군집 분류) |
| `train_det.py` | 모델 B 학습 |
| `eval_all.py` | 원본 홀드아웃·Isaac 시험에서 팀 방식, A, B를 같은 규칙으로 비교 |
| `eval_v2.py` | v1(22클래스)과 v2(23클래스) 모델을 같은 v2 프레임으로 비교 |
| `run_gen_synth.sh` | 합성 LiDAR 청크 생성(YOLO와 같은 시드·시작 번호) |
| `run_after_render.sh` | v1 전체: 합성 생성 → 전처리 → 두 모델 학습 → 평가 |
| `run_cls_eval.sh` | 분류기 재학습과 평가 |
| `tools/make_gen_lidar.py` | YOLO 생성기에서 `gen_lidar.py`를 만드는 문자열 치환 스크립트 |
| `tools/make_release.py` | v1 릴리스 파일 생성과 검사 |
| `tools/release_lidar.py` | `model-lidar-20261108` 릴리스 업로드(토큰은 출력하지 않음) |
| `tools/make_v2_local.py` | v2 모델을 릴리스 형식으로 저장(로컬용) |
| `tools/smoke_cls.py`, `smoke_det.py`, `smoke_eval.py` | 작은 데이터로 분류기·검출기·평가 동작 확인 |
| `release/lidar_models.py` | 추론용 로더(릴리스 자산과 같은 파일) |
| `release/notes.md` | `model-lidar-20261108` 릴리스 본문 |

## 저장소에 넣지 않은 것

- `data/`(합성 LiDAR, 전처리 프레임, 캐시), `runs/`, `results/`, `logs/`, `release/`의 `.pt`와 이전 판 폴더.
- `pylibs/`(pip `--target`으로 설치한 numpy·scipy·shapely 사본, 약 200 MB).
- 백업 `*.bak_v1`, `__pycache__`.
- 팀 코드 사본 `team_repo/`(이 저장소 자체이므로 `lidar/`를 그대로 씀).
