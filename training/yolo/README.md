# training/yolo — 카메라 객체 검출 모델(YOLO26s) 학습

골리앗 크레인 주변의 사람·차량·장비를 카메라 영상에서 찾는 YOLO26s 모델을 만든 코드입니다.
원본 ROS bag(1차 2026-10-09, 2차 2026-11-22, 실측 2026-11-19)과 Isaac Sim 합성 데이터로 학습했고,
결과 모델은 이 저장소의 GitHub 릴리스로 공개되어 있습니다. NUC에서 모델을 실행하는 ROS 2 노드는 이 폴더가 아니라 별도 작업(`camera/`, `fusion/`)에서 다룹니다.

- 이 폴더에는 **코드와 분할 파일만** 있습니다. 데이터셋, bag, 학습 결과(`runs/`), 가중치, 로그는 `.gitignore`로 막혀 있습니다.
- 스크립트는 원래 Windows PC 한 대에서 실행했습니다. 개인 PC 경로는 모두 저장소 기준 경로나 환경 변수로 바꿨고, 그 외 동작은 원본과 같습니다.

## 버전 요약

| 버전 | 날짜 | 클래스 | 학습 데이터 | 학습 스크립트 | 릴리스 |
|---|---|---|---|---|---|
| v1 | 2026-11-04 | 22 | 1차 실제 + Isaac 합성(고정 카메라) | `train.py` (`MODE=real_synth`) | `model-yolo26s-20261104` |
| v1 varied | 2026-11-04 | 22 | + Isaac 다양화 합성(카메라·날씨·LiDAR 각도 변화) | `train.py` (`MODE=real_synth_v`) | `model-yolo26s-varied-20261104` |
| v2 / v2.1 | 2026-11-26 | 23 (`large_vehicle` 추가) | 1차·2차 실제 + 다시 렌더링한 합성 + 라벨 정리 | `train2.py` | `model-v2-20261126`(대체됨), `model-v2.1-20261126` |
| v3 (최종) | 2026-11-28 | 23 | v2.1 데이터 + 11/19 실측 실제 프레임 + 그 Isaac 쌍둥이 | `train3.py` | `model-v3-20261129` (latest) |

## 공개 모델 (GitHub 릴리스)

2026-12-15에 API로 확인한 릴리스입니다. 가중치는 저장소가 아니라 릴리스 자산으로만 배포합니다.

| 태그 | 들어 있는 파일 |
|---|---|
| [`model-v3-20261129`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v3-20261129) | `yolo26s_capstone_v3_20261129.pt`, `..._openvino960.zip`, LiDAR v2.1 모델 A/B, `lidar_models.py` |
| [`model-v2.1-20261126`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v2.1-20261126) | `yolo26s_capstone_v2.1_20261126.pt`, `..._openvino960.zip`, LiDAR v2.1 |
| [`model-v2-20261126`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v2-20261126) | v2 (v2.1로 대체됨) |
| [`model-yolo26s-varied-20261104`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-yolo26s-varied-20261104) | `yolo26s_capstone_varied_20261104.pt`, `rt_yolo_lidar_fast.py` |
| [`model-yolo26s-20261104`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-yolo26s-20261104) | `yolo26s_capstone_20261104.pt`, `rt_yolo_lidar.py`, `rt_yolo_lidar_fast.py` |

LiDAR 모델만 담은 `model-lidar-20261108`은 `training/lidar/README.md`를 보세요.

## 주요 수치 (출처 보고서 그대로)

v3 결과, [`results/README_v3.md`](results/README_v3.md) (`eval3.py`, conf 0.25·IoU 0.5 기준 재현율/정밀도):

| 세트 | v2.1 mAP50 / 50-95 | v3 mAP50 / 50-95 |
|---|---|---|
| 11/19 실제 홀드아웃 (S06·S07, 189장) | 0.299 / 0.079 | 0.987 / 0.917 |
| 11/19 Isaac 쌍둥이 (정확 라벨, 189장) | 0.366 / 0.088 | 0.966 / 0.878 |
| 1차 홀드아웃 (S7, 75장) | 0.974 / 0.881 | 0.965 / 0.918 |
| 2차 홀드아웃 (S06·S10, 75장) | 0.995 / 0.785 | 0.968 / 0.792 |

- 9개 실측 시나리오는 한 연속 녹화를 잘라 만든 것이라, 학습 프레임과 3 s 이상 떨어진 158장만 보면 0.982 / 0.898입니다(같은 보고서).
- 2차 홀드아웃은 중간 버전 선택에 쓰여 낙관적인 값입니다(같은 보고서).

v2.1 결과는 [`results/README_v2.md`](results/README_v2.md), sim-to-real 격차(Isaac만으로 학습한 모델이 실제 영상에서 mAP50-95 −0.045, 실제 학습 모델의 95.5 %)는 [`results/README_simreal.md`](results/README_simreal.md)에 있습니다.

## 환경

| 항목 | 버전 (원래 PC의 가상환경에서 확인) |
|---|---|
| Python (학습용 venv) | 3.12.4 |
| ultralytics | 8.4.201 |
| torch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| openvino | 2026.4.1 (OpenVINO 960 내보내기) |
| numpy, opencv-python, pillow, pyyaml, matplotlib | 2.5.4, 5.0.0.93, 13.0.0, 6.0.3, 3.11.2 |
| scipy, shapely | 1.18.1, 2.2.0 (`--target`으로 `training/lidar/pylibs`에 설치, `PYTHONPATH`로만 사용) |
| Isaac Sim (합성 데이터 생성) | 4.2.0.2, conda 환경 `env_isaacsim42`(Python 3.10) |
| GPU | 10 GB급 GPU 한 장. Isaac과 학습을 동시에 돌리지 않았습니다 |

설치 예시(Windows, Git Bash 기준):

```bash
cd training/yolo
python -m venv venv
venv/Scripts/python.exe -m pip install ultralytics==8.4.201 openvino pyyaml matplotlib
# 2차·실측 데이터 처리에 쓰는 scipy, shapely (Isaac 파이썬이 보지 않게 별도 폴더에 설치)
venv/Scripts/python.exe -m pip install --target ../lidar/pylibs scipy shapely
```

- Isaac 파이썬에 `PYTHONPATH=.../pylibs`를 주면 안 됩니다. 그 scipy는 numpy 2용이라 `omni.isaac.core`가 import에 실패합니다.
- `yolo26s.pt`(COCO 사전학습)는 ultralytics가 처음 실행 때 내려받습니다.

## 경로 설정

| 환경 변수 | 기본값 | 쓰는 곳 |
|---|---|---|
| `CAPSTONE_ISAAC` | `<repo>/simulation/isaac` | 합성 데이터 생성, 2차·실측 bag 읽기, Isaac 쌍둥이 bag |
| `CAPSTONE_LIDAR` | `<repo>/training/lidar` | LiDAR 증강 그림(`aug_evidence.py`), 릴리스 도구, 셸 스크립트 |
| `CAPSTONE_YOLO` | `<repo>/training/yolo` | 셸 스크립트 |
| `CAPSTONE_BAGS_1ST` | `~/Downloads/rosbag_20261009/캡스톤디자인2_ROSbag_20261009` | 1차 원본 bag 폴더(`common.py`) |
| `PY` | `$CAPSTONE_YOLO/venv/Scripts/python.exe` (일부 스크립트) | 학습용 파이썬 |
| `GITHUB_LOGIN` | 없음 | 릴리스 도구가 업로드 파일에서 찾을 GitHub 로그인 이름(선택) |

2차(`CAPSTONE_BAGS_2ND`)와 실측(`CAPSTONE_BAGS_REAL`) bag 위치는 `simulation/isaac` 코드가 읽습니다(`simulation/isaac/README.md`).
셸 스크립트는 자기 위치에서 저장소 루트를 찾으므로, 저장소 안에서는 환경 변수 없이 실행됩니다.

## 파이프라인

모든 명령은 `training/yolo`에서 실행합니다. `PY=venv/Scripts/python.exe`, `ISAAC_PY=~/anaconda3/envs/env_isaacsim42/python.exe`로 둡니다.
Isaac 스크립트에는 `OMNI_KIT_ACCEPT_EULA=YES PYTHONUTF8=1`이 필요하고, `PYTHONPATH`는 비워 둡니다.

### v1 (2026-11-04)

1. Isaac 합성 데이터와 학습을 한 번에 돌립니다. 청크마다 별도 프로세스라 충돌해도 한 청크만 잃습니다.
   ```bash
   ./run_pipeline.sh            # gen_synth.py: tune 300장(seed 900), train 6000장(seed 1-4, 1500장씩) → train.py
   ```
2. 원본 bag → YOLO 데이터(학습/조기 종료/홀드아웃, bag 단위 분할):
   ```bash
   $PY build_real.py            # dataset/real/{train,tune,holdout}
   ```
3. 실제만 / 실제+합성 두 모델을 학습하고 홀드아웃을 한 번 평가합니다.
   ```bash
   ./run_train2.sh              # MODE=real_only, real_synth 로 train.py → eval_holdout.py
   ```
4. 다양화 합성 데이터(카메라 자세·렌즈, LiDAR 각도, 시각·태양)와 그 모델, 시나리오별·Isaac 시험 평가:
   ```bash
   ./run_vary.sh                # gen_synth.py --vary → synth_v, MODE=real_synth_v 학습, eval_scenarios.py, eval_vtest.py
   ```

### v2 / v2.1 (2026-11-25~26, 23클래스)

1. 같은 배치·시드로 다시 렌더링하면서 이전 방해물체(버스, 소방차 등)에 라벨을 붙입니다.
   ```bash
   ./run_v2_gen.sh              # gen_synth2.py → dataset/synth2 (6000), synth2_v train 6000 / vtest 300
   ```
2. 라벨 정리(독립 데이터 검사에서 찾은 문제). `run_v2_train2.sh`가 1~2번째 줄을 실행합니다.
   ```bash
   $ISAAC_PY gen_synth2.py --dataset _plate --split x --seed 1 --n 1 --depth-plate dataset/depth_plate_fixed.npy
   $PY fix_v2_labels.py --plate dataset/depth_plate_fixed.npy synth2/train synth2_v/train synth2_v/vtest
   $PY fix_v2_bg.py             # 고정 카메라: 가려진 주차 물체 판정
   $ISAAC_PY gen_synth2.py --dump-props dataset/yard_props.json   # 주차 물체 정확한 박스 (저장소에 포함)
   $PY grey_v2_bg.py            # 이동 카메라: 주차 물체 회색 처리
   $PY grey_v2_bg2.py           # v2.1: 라벨 박스 앞 주차 물체 추가 처리
   $PY make_exclude_v2.py       # 물체가 겹친 1,902장 → dataset/exclude_v2.txt (저장소에 포함)
   ```
3. 실제 데이터(1차는 S7 전체를 홀드아웃으로, 2차는 bag 단위 분할):
   ```bash
   V2=1 $PY build_real.py       # dataset/real_v2
   PYTHONPATH=../lidar/pylibs CUDA_VISIBLE_DEVICES= $PY build_b2.py   # dataset/real_b2 (분할: b2_data.SPLIT)
   ```
4. LiDAR 전처리·학습, YOLO 학습, OpenVINO 960 내보내기, 평가를 순서대로 돌립니다.
   ```bash
   ./run_v2_final.sh            # training/lidar 의 prep_synth.py, train_cls.py, train_det.py 포함
   ```
   YOLO 부분만 돌릴 때: `$PY train2.py` → `$PY eval2.py`.

### v3 (2026-11-28, 최종)

1. 11/19 실측 bag과 Isaac 쌍둥이 bag(`simulation/isaac/real`이 만든 `out/real_bags`)에서 데이터를 만듭니다. 분할은 시나리오 단위(학습 S01–S05·S08, 조기 종료 S09, 홀드아웃 S06·S07)입니다.
   ```bash
   export PYTHONPATH=../lidar/pylibs
   $PY build_real19.py extract  # CPU: bag에서 이미지
   $PY build_real19.py teacher  # GPU: teacher 3모델 앙상블 (yolo11x-seg, yolo26m-seg, yolo26m-pose)
   $PY build_real19.py labels   # CPU: 의사 라벨 + 무시 영역 → dataset/real19, dataset/isaac19
   ```
   teacher 가중치는 `simulation/isaac/real/site/models/`, `real/tracks/models/`에 둡니다(저장소에 없음, ultralytics 공식 가중치).
2. 학습과 평가:
   ```bash
   $PY train3.py                # runs/yolo26s_v3, 조기 종료 = 실제 tune 세 출처의 mAP50-95 평균(3 epoch 이동평균, patience 15)
   $PY eval3.py                 # v2.1과 v3를 같은 세트로 평가
   ```
3. sim-to-real 측정:
   ```bash
   $PY simreal_prep.py          # Isaac v8.1 프레임 갱신, 같은 순간 쌍둥이에 teacher 라벨
   $PY simreal_train.py R S SR  # 실제만 / Isaac만 / 둘 다 (COCO에서 시작, 최대 60 epoch)
   $PY simreal_eval.py          # results/simreal.json
   $PY simreal_fig.py           # results/simreal_fig.png
   ```

### 릴리스

```bash
$PY tools/clean_pt.py runs/<run>/weights/best.pt <out>.pt      # 추론에 필요한 정보만 남김 (로컬 경로 제거)
CUDA_VISIBLE_DEVICES= PYTHONPATH="../lidar/pylibs;." $PY tools/release_v3.py --dry   # release_v3/ 만들고 검사
CUDA_VISIBLE_DEVICES= PYTHONPATH="../lidar/pylibs;." $PY tools/release_v3.py --upload-built
```

- 검사 항목: 모든 파일(zip, .pt 내부 포함)에 로컬 경로·사용자 이름·토큰이 없는지, 정리한 .pt와 OpenVINO가 원래 모델과 같은 결과를 내는지, 클래스 23종.
- 토큰은 `git credential fill`에서 읽고 출력하지 않습니다.

## 입력과 출력

| 단계 | 입력 | 출력 (모두 git 제외) |
|---|---|---|
| `build_real.py` | 1차 bag (`CAPSTONE_BAGS_1ST`) | `dataset/real`, `dataset/real_v2` |
| `build_b2.py` | 2차 bag, Isaac 장면 파일 | `dataset/real_b2` |
| `build_real19.py` | 실측 bag, Isaac 쌍둥이 bag | `dataset/real19`, `dataset/isaac19`, `*_teacher_raw.json` |
| `gen_synth*.py` | Isaac 실사 장면(`simulation/isaac`), NVIDIA 에셋 | `dataset/synth*`(이미지, 라벨, LiDAR, meta) |
| `train*.py` | 위 데이터 목록 | `runs/<이름>/weights/best.pt`, `last.pt` |
| `eval*.py`, `simreal_eval.py` | 모델, 홀드아웃 | `results/*.json` |

라벨 형식은 YOLO txt(클래스 id, 정규화 중심·크기)이고, 클래스 목록은 `common.CLASSES`(23종, 0~21번은 v1과 같음)입니다.

## 파일 목록

**공통·데이터**

| 파일 | 내용 |
|---|---|
| `common.py` | 클래스 목록, GT 3D 박스 → 2D 라벨 투영 규칙, 1차 bag 읽기, 1차 분할 |
| `b2_data.py` | 2차 bag 공통 분할(`SPLIT`), 프레임 선택, 클래스 매핑 (YOLO·LiDAR 공용) |
| `build_real.py` | 1차 원본 bag → YOLO 이미지·라벨, 라벨 없는 주차 물체는 회색 무시 영역 |
| `build_b2.py` | 2차 bag → YOLO 데이터, 이동 카메라(S10) 무시 영역 재투영 |
| `build_real19.py` | 11/19 실측 bag(teacher 의사 라벨)과 Isaac 쌍둥이(정확 라벨) → v3 데이터 |
| `gen_synth.py` | Isaac Sim 합성 데이터(v1, 22클래스). `--vary`로 다양화 세트 |
| `gen_synth2.py` | v2 합성 데이터(방해물체 라벨, LiDAR·meta 저장, `--depth-plate`, `--dump-props`) |
| `fix_v2_labels.py` | v2 합성 라벨 수정(세미트럭, 스태커, 선체 뒤 가림, 주차 물체) |
| `fix_v2_bg.py` | 고정 카메라 세트의 주차 물체 가림을 픽셀로 판정 |
| `grey_v2_bg.py` | 이동 카메라 세트의 주차 물체 회색 처리 |
| `grey_v2_bg2.py` | v2.1: 라벨 박스 앞 주차 물체 추가 회색 처리 |
| `make_exclude_v2.py` | 물체끼리 겹친 합성 프레임 목록 → `dataset/exclude_v2.txt` |
| `dataset/b2_drop_shared.json` | 2차 S08에서 학습 bag과 같은 자리라서 뺀 2프레임 |
| `dataset/exclude_v2.txt` | v2 이후 모든 목록에서 뺀 합성 프레임 1,902장 |
| `dataset/yard_props.json` | Isaac 장면의 주차 물체 월드 박스 |

**학습·평가**

| 파일 | 내용 |
|---|---|
| `train.py` | v1 학습(`MODE=real_only|real_synth|real_synth_v`), 조기 종료는 원본 tune만 |
| `train2.py` | v2/v2.1 학습(23클래스, 실제 반복 8·4배) |
| `train3.py` | v3 학습(출처별 tune 점수 평균 fitness, 실제 반복 11·6·3배) |
| `eval_holdout.py` | v1 홀드아웃 평가와 YOLO+LiDAR 거리 확인 그림 |
| `eval_scenarios.py` | 시나리오별·35개 bag별 값 |
| `eval_vtest.py` | Isaac 다양화 시험(날씨·카메라·LiDAR 각도) |
| `eval2.py` | v1과 v2를 같은 v2 홀드아웃·Isaac 시험으로 평가 |
| `eval3.py` | v2.1과 v3를 같은 세트로 평가(배포와 같은 predict 경로) |
| `aug_evidence.py` | 2차 bag 프레임이 증강되어 학습된다는 근거 그림·수치 |
| `simreal_prep.py`, `simreal_train.py`, `simreal_eval.py`, `simreal_fig.py` | sim-to-real 격차 측정 데이터·학습·평가·그림 |
| `rt_yolo_lidar.py` | YOLO + LiDAR 실시간 확인 ROS 2 노드(bag 재생용, 릴리스의 `rt_yolo_lidar_fast.py`와 같음) |
| `ref_lidar/tools/*.py` | 초기 타당성 검사: rosbag2 리더(`bagread.py`), bag 확인, GT 박스 기반 LiDAR 거리 추정, 요약 |

**셸 스크립트**

| 파일 | 내용 |
|---|---|
| `run_pipeline.sh` | v1 합성 생성(청크별 재시도) → `train.py` |
| `run_train2.sh` | v1 실제만/실제+합성 학습과 평가 |
| `run_vary.sh` | 다양화 합성 생성 → 학습 → 평가 |
| `run_v2_gen.sh` | v2 합성 생성 |
| `run_v2_train.sh`, `run_v2_train2.sh` | v2 첫 학습 단계(두 번째는 라벨 수정 포함) |
| `run_v2_lidar.sh`, `run_v2_yolo.sh` | v2 LiDAR 학습 후 YOLO 학습·내보내기 |
| `run_v2_retrain.sh` | 조기 종료 세트를 키운 v2 재학습 |
| `run_v2_final.sh` | v2.1 최종: LiDAR 전처리·학습, YOLO, OpenVINO, 평가 |
| `run_v2_export.sh` | v2 OpenVINO 960 내보내기 |

**도구·검증**

| 파일 | 내용 |
|---|---|
| `tools/clean_pt.py` | 공개용 .pt 정리(추론 정보만) |
| `tools/release_varied.py` | `model-yolo26s-varied-20261104` 릴리스 |
| `tools/release_v2.py` | `model-v2*-20261126` 릴리스(검사 함수 `scan` 포함) |
| `tools/release_v3.py` | `model-v3-20261129` 릴리스(`--dry`, `--upload-built`, `--notes-only`) |
| `tools/check_v.py`, `tools/check_v2.py` | 합성 라벨 확인 그림, LiDAR가 빈 물체 원인 확인 |
| `tools/check_s1b.py` | S1b 물체 라벨 규칙 확인 |
| `tools/notion_table.py` | bag별 결과 마크다운 표 |
| `results/verify_v3/v_*.py` | v3 독립 검증: 분할 오염(`v_leak`), 재계산(`v_eval`), 원본 프레임(`v_raw`, `v_render`), val 대비(`v_valdiff*`), 요약(`v_summary`, `results/verify_v3`에서 실행) |
| `results/README_v2.md`, `README_v3.md`, `README_simreal.md`, `simreal_notes.md` | 버전별 결과 보고서(원문 그대로, 경로만 정리) |

보고서 안의 `capstone_yolo`, `capstone_lidar`, `capstone_isaac`은 각각 이 저장소의 `training/yolo`, `training/lidar`, `simulation/isaac`입니다.

## 저장소에 넣지 않은 것

- 데이터: `dataset/` 아래 이미지·라벨·목록·teacher 원시 결과, 원본 bag. 원본 bag은 팀 공유 위치에서 받습니다.
- 학습 결과와 가중치: `runs/`, `release_*`, `yolo26s.pt`, OpenVINO 파일. 공개 모델은 위 릴리스에 있습니다.
- 로그와 확인용 이미지: `*.log`, `*.jpg`, `*.png`, PDF 추출물.
- 한 번만 쓰고 이미 적용된 패치 스크립트(`tools/patch_gen_vary.py`, `tools/patch_isaac_v3.py`), 에셋 조사용 스크립트(`tools/probe_*.py`, `tools/test_v3.sh`), 이전 생성기 사본(`tools/gen_synth_v1.py`), 백업(`*.bak*`).
