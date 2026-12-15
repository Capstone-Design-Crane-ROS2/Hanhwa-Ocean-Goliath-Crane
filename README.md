# Hanhwa-Ocean-Goliath-Crane

동국대학교 캡스톤디자인 2팀 "한화오션 골리앗 크레인 충돌 방지" 프로젝트입니다.
골리앗 크레인 앞의 사람·차량·장비를 카메라와 LiDAR로 찾고, 크레인 앞면까지 거리와 충돌까지 남은 시간으로
위험 단계(정상 / 주의 / 경고)를 판단해 RViz2와 시연 창에 보여 주는 ROS 2 Humble 시스템입니다.

> 위험 단계 기준(`config/risk.yaml`)은 개발 중에 정한 임시값입니다. 실제 현장의 안전 기준이나 안전 장치로 쓸 수 없습니다.

- 사용자 매뉴얼(시연 창 사용법): [`docs/MANUAL.md`](docs/MANUAL.md)

## 목표

골리앗 크레인은 운전석에서 크레인 바로 앞이 잘 보이지 않습니다. 이 프로젝트의 목표는 다음과 같습니다.

- 카메라 영상에서 사람, 차량, 지게차, 자재 등 23종을 찾습니다(YOLO26s, OpenVINO).
- LiDAR 점군에서 물체를 분리·추적해 위치, 속도, 크레인 앞면까지 거리와 충돌까지 시간(TTC)을 구합니다.
- LiDAR 물체에 카메라가 알아낸 이름을 붙입니다(카메라–LiDAR 퓨전).
- 거리와 TTC로 위험 단계를 정하고, 센서 입력이 끊기면 점검 필요(FAULT)를 냅니다.
- 이 전체를 Intel NUC 한 대에서 녹화 데이터(ROS 2 bag)를 재생하며 실시간으로 돌립니다.

데이터는 가상 조선소에서 녹화한 시뮬레이션 bag(1차 2026-10-09, 2차 2026-11-22)과 운동장에서 실제 센서로 녹화한
실측 bag(2026-11-19)입니다. 학습에는 이 장면들을 Isaac Sim 디지털 트윈으로 다시 만든 합성 데이터도 더했습니다.

## 시스템 구성

```mermaid
flowchart LR
  subgraph SENS["센서 입력 (bag 재생)"]
    CAM["카메라<br/>/rgb"]
    LID["LiDAR<br/>/point_cloud_A"]
  end

  subgraph LCH["LiDAR 체인 (lidar/)"]
    MRG["lidar_merge_360"] --> ROI["lidar_roi_node"] --> VOX["lidar_voxel_node"] --> GND["lidar_ground_node"] --> OBJ["lidar_object_node<br/>/lidar/objects"]
  end

  CAM --> DET["camera_detector_node (camera/)<br/>YOLO26s · OpenVINO<br/>/camera/detections"]
  LID --> MRG
  CAM --> MRG
  DET --> FUS["fusion_node (fusion/)<br/>/fusion/objects"]
  OBJ --> FUS
  MRG -- "/lidar/merge_sync" --> FUS
  OBJ --> RISK["risk_node (risk/)<br/>/risk/state · /risk/level · /risk/markers"]
  FUS -. "클래스 이름만" .-> RISK
  FUS --> OVL["fusion_overlay_node<br/>/fusion/overlay"]
  RISK --> OVL
  RISK --> RVIZ["RViz2"]
  OVL --> RVIZ
  OBJ --> RVIZ
  RISK --> DEMO["시연 창 (demo/, PyQt5)"]

  subgraph OFF["오프라인 (학습용 PC)"]
    BAGS["원본 bag<br/>1차 · 2차 시뮬레이션, 11/19 실측"] --> ISAAC["Isaac Sim 디지털 트윈<br/>simulation/isaac"]
    BAGS --> TY["YOLO 학습<br/>training/yolo"]
    BAGS --> TL["LiDAR 모델 학습<br/>training/lidar"]
    ISAAC -- "합성 데이터 · 쌍둥이 bag" --> TY
    ISAAC -- "합성 LiDAR" --> TL
  end

  TY -- "GitHub 릴리스 model-v3-20261129<br/>(OpenVINO 960)" --> DET
  TL -. "GitHub 릴리스 (NUC 실행 경로에서는 쓰지 않음)" .-> REL["LiDAR 모델 A/B"]
```

- 위험 단계는 `/lidar/objects`가 올 때마다 바로 계산합니다. 퓨전 결과는 물체 이름(클래스)만 붙이고 단계는 바꾸지 않습니다(`risk/risk_node.py`).
- 노드는 ROS 2 패키지가 아니라 스크립트로 실행하고, `launch/crane_safety.launch.py`가 함께 띄우고 함께 끕니다.
- 시연 창은 같은 launch 파일을 실행하고 `/risk/state`를 받아 위험 단계를 크게 보여 줍니다.

## 저장소 구성

| 폴더 | 내용 |
|---|---|
| [`camera/`](camera/) | YOLO 카메라 인식 노드(`camera_detector_node.py`, OpenVINO `intel:gpu`, 입력 크기 960)와 LiDAR 짝 영상 우선 처리(`frame_picker.py`) |
| [`config/`](config/) | 데이터셋별 시스템 설정(`system/`), 위험 임계값(`risk.yaml`), 퓨전 설정(`fusion/`), LiDAR 설정(`lidar/`), RViz2 설정(`rviz/`) |
| [`demo/`](demo/README.md) | 시연 창(PyQt5): 장면 24개 목록, 시작·정지, 위험 단계 표시, bag의 SSD 압축 사본 |
| [`docs/`](docs/) | 단계별 개발 보고서(3~11단계), 결과 파일(`results/`), 사용자 매뉴얼([`MANUAL.md`](docs/MANUAL.md)) |
| [`fusion/`](fusion/) | 카메라–LiDAR 퓨전 노드(`fusion_node.py`)와 카메라 영상 위 표시 노드(`fusion_overlay_node.py`) |
| [`launch/`](launch/) | 전체 실행 파일 `crane_safety.launch.py` |
| [`lidar/`](lidar/) | LiDAR 결합·ROI·voxel·지면 제거·물체 추정·추적 노드. 사용법은 [`docs/lidar_object_estimation.md`](docs/lidar_object_estimation.md) |
| [`risk/`](risk/) | 위험 단계 판단 노드(`risk_node.py`), 판단 규칙, RViz2 표시, 퓨전 이름 연결 |
| [`simulation/isaac/`](simulation/isaac/README.md) | Isaac Sim 4.2 디지털 트윈과 원본과 같은 형식의 bag 재현(1차·2차·실측) |
| [`tests/`](tests/) | 단위 테스트(unittest) |
| [`tools/`](tools/) | 평가(GT 비교), 토픽 모니터, bag 일괄 실행(`run_risk_bags.sh`, `run_real_bags.sh`), 실행 시간 측정 |
| [`training/yolo/`](training/yolo/README.md) | 카메라 검출 모델(YOLO26s) 학습·평가·릴리스 코드 |
| [`training/lidar/`](training/lidar/README.md) | LiDAR 군집 분류기(A)와 3D 검출기(B) 학습·평가·릴리스 코드 |

## 실행 환경

| 항목 | 내용 | 출처 |
|---|---|---|
| 실행 컴퓨터 | Intel NUC (Intel Core Ultra 5, 32 GB), Ubuntu 22.04 | [`docs/MANUAL.md`](docs/MANUAL.md) |
| ROS | ROS 2 Humble (`/opt/ros/humble`) | `launch/crane_safety.launch.py`, `demo/crane_demo.sh` |
| LiDAR·위험·퓨전·시연 창 | 시스템 `python3` + rclpy, numpy, scipy, PyYAML, OpenCV, PyQt5 | 각 노드의 import |
| 카메라 인식 | 별도 가상환경 `~/venv_camera`(ultralytics, OpenVINO), 장치 `intel:gpu` | `camera/camera_detector_node.py` |
| 시뮬레이션 센서 | LiDAR OS1 128채널(최대 120 m), 카메라 1920×1080 | `simulation/isaac/README.md` |
| 실측 센서 | Livox MID-360(`/livox/points`), RealSense D435i 컬러 영상 | `config/system/real_20261119.yaml` |
| 학습 PC | Python 3.12.4, ultralytics 8.4.201, torch 2.11.0+cu128, OpenVINO 2026.4.1, 10 GB급 GPU 한 장 | `training/yolo/README.md` |
| 디지털 트윈 | Isaac Sim 4.2.0.2 (Python 3.10) | `simulation/isaac/README.md` |

## 빠른 시작 (NUC)

### 1. 준비

```bash
git clone https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane.git
cd Hanhwa-Ocean-Goliath-Crane
source /opt/ros/humble/setup.bash
```

- 빌드 단계는 없습니다. 저장소에 `package.xml`과 `setup.py`가 없고, launch 파일이 각 스크립트를 인터프리터로 직접 실행합니다.
- 카메라 모델: 릴리스 [`model-v3-20261129`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v3-20261129)의
  `yolo26s_capstone_v3_20261129_openvino960.zip`을 풀어
  `~/capstone_rt/yolo26s_capstone_v3_20261129_openvino960/yolo26s_capstone_v3_20261129_openvino_model`에 둡니다(카메라 노드 기본 경로).
  다른 곳에 두면 `camera_model:=<폴더>`로 지정합니다.

### 2. launch로 실행

LiDAR 체인과 위험 판단만 실행하고 bag을 재생합니다(2차 시뮬레이션).

```bash
ros2 launch launch/crane_safety.launch.py \
    params_file:=config/system/dataset_20261122.yaml \
    bag_path:=<bag 폴더> exit_on_bag_end:=true rviz:=true
```

카메라 인식, 퓨전, 영상 표시까지 켭니다.

```bash
ros2 launch launch/crane_safety.launch.py \
    params_file:=config/system/dataset_20261122.yaml \
    bag_path:=<bag 폴더> exit_on_bag_end:=true rviz:=true \
    enable_camera:=true enable_fusion:=true enable_overlay:=true \
    fusion_dir:=$(pwd) camera_python:=$HOME/venv_camera/bin/python bag_delay_s:=15.0
```

- 1차 시뮬레이션: `params_file:=config/system/dataset_20261009.yaml rviz_config:=config/rviz/crane_safety_20261009.rviz`
- 실측(11/19): `tools/run_real_bags.sh <출력 폴더> <bag 폴더>...`가 `config/system/real_20261119.yaml`과 토픽 바꾸기·정적 TF를 넘겨 실행합니다.
- 임계값 바꾸기: `risk_overrides:="t_warn_s:=2.5 raise_frames_caution:=3"` 또는 `risk_params:=<yaml>`

주요 launch 인자(전체 목록과 설명은 `launch/crane_safety.launch.py`의 `ARGS`):

| 인자 | 기본값 | 내용 |
|---|---|---|
| `params_file` | 빈 값(코드 기본값) | 데이터셋·현장 설정 `config/system/*.yaml` |
| `lidar_nodes` | `merge,roi,voxel,ground,object` | 띄울 LiDAR 노드 |
| `enable_risk` / `risk_params` / `risk_overrides` | `true` / `config/risk.yaml` / 빈 값 | 위험 판단 노드와 임계값 |
| `enable_camera` / `camera_python` / `camera_model` | `false` / 빈 값 / 빈 값(노드 기본 모델) | YOLO 카메라 노드 |
| `enable_fusion` / `enable_overlay` / `fusion_dir` | `false` / `false` / 빈 값 | 퓨전 노드, 영상 표시 노드, `camera/`·`fusion/`이 있는 폴더 |
| `bag_path` / `bag_rate` / `bag_delay_s` | 빈 값 / `1.0` / `4.0` | 재생할 bag, 배속, 재생 전 대기 |
| `bag_topics` / `bag_remaps` / `static_tf` | 빈 값 | 실측 데이터용 토픽 선택·바꾸기, 정적 TF |
| `exit_on_bag_end` | `false` | 재생이 끝나면 모두 종료 |
| `rviz` / `rviz_config` | `false` / `config/rviz/crane_safety_20261122.rviz` | RViz2 |
| `stagger_s` | `0` | 프로세스를 차례로 띄우는 간격 배율(0 = 한꺼번에) |
| `monitor_out` | 빈 값 | `tools/risk_topic_monitor.py` 보고서 경로 |
| `ros_domain_id` | 현재 `ROS_DOMAIN_ID`, 없으면 11 | 모든 프로세스의 ROS 도메인 |

### 3. 시연 창

장면 bag은 `/srv/capstone_data/` 아래 세 폴더(`캡스톤디자인2_ROSbag_20261009`, `캡스톤디자인2_ROSbag_2차_20261122`,
`캡스톤디자인2_ROSbag_실측_20261119`)에 있어야 합니다(`demo/crane_demo.py`).

```bash
demo/copy_to_ssd.py      # 처음 한 번: 장면 24개를 내장 SSD에 무손실 압축(원본 38.6 GB → 약 28 GB)
demo/crane_demo.sh       # 시연 창 열기 (ROS 2 Humble 환경, ROS_DOMAIN_ID 기본 11)
```

창 사용법은 [`docs/MANUAL.md`](docs/MANUAL.md), 창이 하는 일과 기록 파일은 [`demo/README.md`](demo/README.md)에 있습니다.

### 4. 테스트

```bash
python3 -m unittest discover -s tests -v
```

## LiDAR 노드와 토픽

| 노드 | 입력 | 출력 |
|---|---|---|
| `lidar_merge_360.py` | `/point_cloud_A`, `/rgb` | `/point_cloud_360`, `/lidar/merge_sync` |
| `lidar_roi_node.py` | `/point_cloud_360` | `/lidar/points_roi` |
| `lidar_voxel_node.py` | `/lidar/points_roi` | `/lidar/points_voxel` |
| `lidar_ground_node.py` | `/lidar/points_voxel` | `/lidar/points_preprocessed`(launch에서 바꿈, 코드 기본 `/lidar/points_nonground`), `/lidar/points_ground`(`publish_ground:=true`일 때만) |
| `lidar_object_node.py` | `/lidar/points_preprocessed` | `/lidar/objects`, `/lidar/objects/markers`, `/lidar/objects/points` |
| `risk_node.py` | `/lidar/objects`, `/fusion/objects`(이름만) | `/risk/state`, `/risk/level`(0 정상 · 1 주의 · 2 경고 · 3 점검 필요), `/risk/markers` |

- 점군 메시지 타입은 `sensor_msgs/msg/PointCloud2`, 물체·위험 상태는 JSON을 담은 `std_msgs/msg/String`입니다.
- ROI 코드 기본값(단위 m)은 X −50~50, Y −30~30, Z −5~15입니다(`lidar/roi_filter.py`의 `DEFAULT_ROI`). 데이터셋별 값은 `config/system/*.yaml`에 있고,
  실행 시 `--ros-args -p roi.x_min:=-20.0 -p roi.x_max:=20.0`처럼 바꿀 수 있습니다.

## 시연 장면 24개

시연 창의 장면 목록입니다. 시나리오 폴더마다 bag 하나를 쓰고, 이름은 `demo/crane_demo.py`의 `DEMO_BAGS`와 `SCENE_TITLES`에서 왔습니다.
"시연" 열의 ●는 매뉴얼 5.3절에서 시연에 쓰는 7개 장면입니다.

| 묶음 | 목록 이름 | 원본 시나리오 | 보여 주는 것 | 시연 |
|---|---|---|---|---|
| 1차 시뮬레이션 | 차량 갤러리 (차종 인식) | S1a_클래스갤러리_차량 | 여러 차종을 늘어놓은 장면의 차종 인식 | |
| 1차 시뮬레이션 | 소품 갤러리 (콘·드럼 등) | S1b_클래스갤러리_소품 | 콘, 드럼 등 현장 소품 인식 | |
| 1차 시뮬레이션 | 작업자 바로 앞 (경고) | S2_거리스윕_3명 | 작업자가 크레인 앞 1 m에 서 있음. 짧아서 되풀이 | ● |
| 1차 시뮬레이션 | 차량 8방향 (방향별 인식) | S4_차량방향_8방향 | 차량을 8방향으로 놓았을 때의 인식 | |
| 1차 시뮬레이션 | 트럭 횡단 (정상 · 퓨전 인식) | S7_트럭횡단 | 트럭이 크레인 앞 25 m를 가로지름 | ● |
| 2차 시뮬레이션 | 사람 6명 · 거리별 | S01_거리스윕_사람6명 | 거리를 바꿔 가며 선 사람 6명 | |
| 2차 시뮬레이션 | 차량 3대 · 거리별 | S02_거리스윕_차량3대 | 거리를 바꿔 가며 놓은 차량 3대 | |
| 2차 시뮬레이션 | 사람·차량 혼합 | S03_사람차량_혼합 | 사람과 차량이 함께 있는 장면 | |
| 2차 시뮬레이션 | 작업자 다가옴·멀어짐 (정상 ↔ 주의) | S04_사람_다가옴멀어짐 | 작업자 2명이 다가왔다 멀어지기를 반복 | ● |
| 2차 시뮬레이션 | 승용차 6종 갤러리 | S05_클래스갤러리_승용차6종 | 승용차 6종 인식 | |
| 2차 시뮬레이션 | 대형 차량 4종 (정상 · 차종 인식) | S06_클래스갤러리_대형차량4종 | 버스, 소방차, 미니버스, 구급차 | ● |
| 2차 시뮬레이션 | 사람 방향 (앞·옆·뒤) | S07_사람방향_앞옆뒤 | 앞·옆·뒤를 보고 선 사람 인식 | |
| 2차 시뮬레이션 | 사람 횡단 | S08_사람횡단 | 크레인 앞을 가로지르는 사람 | |
| 2차 시뮬레이션 | 지게차 다가옴 (정상 → 주의) | S09_지게차_다가옴 | 지게차가 크레인 쪽으로 다가옴(매뉴얼 6장 예시) | ● |
| 2차 시뮬레이션 | 크레인 이동 (정상 → 주의) | S10_크레인이동_대각선튀어나옴 | 움직이는 크레인 앞으로 사람·자전거가 튀어나옴. 위험 구역도 크레인을 따라 움직임 | ● |
| 실측 | 제자리 서 있기 | S01_제자리_서있기 | 운동장에서 제자리에 선 사람들 | |
| 실측 | 돌아다니기 | S02_돌아다니기 | 돌아다니는 사람들 | |
| 실측 | 쪼그려 앉기 | S03_쪼그려앉기 | 쪼그려 앉은 사람 | |
| 실측 | 자유 이동 · 엇갈림 | S04_자유이동_엇갈림 | 자유롭게 움직이며 엇갈리는 사람들 | |
| 실측 | 일렬로 서기 | S05_일렬로_서기 | 일렬로 선 사람들 | |
| 실측 | 흩어지기 | S06_흩어지기 | 흩어지는 사람들 | |
| 실측 | 한곳에 모이기 | S07_한곳에_모이기 | 한곳으로 모이는 사람들 | |
| 실측 | 빈 운동장 (물체 없음) | S08_빈운동장 | 물체가 없는 운동장. 센서 옆 녹화자 때문에 경고가 나올 수 있음 | |
| 실측 | 근접 통과 (주의 → 경고 → 주의) | S09_근접통과_2명_나란히걷기 | 2명이 센서 바로 앞을 나란히 걸어 지나감(크레인 없음, 가상 앞면) | ● |

실측 장면에는 실제 크레인이 없어서 가상 크레인 앞면(world x = 2.0 m)으로 판단합니다. 실측의 위험 단계는 로직 동작 확인용이며 충돌 위험 정확도가 아닙니다([`docs/report_step11_real_integration.md`](docs/report_step11_real_integration.md)).

## 결과

아래 수치는 모두 저장소 안 보고서에 적힌 값 그대로입니다.

**카메라 검출 YOLO26s v3** ([`training/yolo/results/README_v3.md`](training/yolo/results/README_v3.md), mAP50 / mAP50-95)

| 평가 세트 | v2.1 | v3 (최종) |
|---|---|---|
| 11/19 실측 홀드아웃 (S06·S07, 189장) | 0.299 / 0.079 | 0.987 / 0.917 |
| 11/19 Isaac 쌍둥이 (189장) | 0.366 / 0.088 | 0.966 / 0.878 |
| 1차 홀드아웃 (S7, 75장) | 0.974 / 0.881 | 0.965 / 0.918 |
| 2차 홀드아웃 (S06·S10, 75장) | 0.995 / 0.785 | 0.968 / 0.792 |

- 2차 홀드아웃은 중간 버전 선택에 쓰여 낙관적인 값입니다(같은 보고서).
- Isaac 데이터로만 학습한 모델은 실제 영상에서 mAP50-95가 0.045 낮고, 같은 장수의 실제 데이터로 학습한 모델의 95.5 %입니다([`training/yolo/results/README_simreal.md`](training/yolo/results/README_simreal.md)).

**LiDAR 물체 추정과 위험 판단** (`docs/` 단계별 보고서)

- 1차 35개 bag에서 관측 가능한 GT 물체의 98.8 %(5,926/6,000)가 군집과 매칭되고, 사람 위치 오차 p50 0.02 m, 거리 MAE 0.04 m입니다([`docs/report_step3_lidar_objects.md`](docs/report_step3_lidar_objects.md)).
- 속도 유효성 판정으로 S7 이동 트럭의 속도 오차 p95가 0.60 → 0.13 m/s, 거짓 TTC 경보가 29 → 0건으로 줄었습니다([`docs/report_step4_lidar_velocity_ttc.md`](docs/report_step4_lidar_velocity_ttc.md)).
- 45개 bag(1차 35, 2차 10) 재생에서 `/lidar/objects` 3,596프레임 모두에 위험 판단이 나왔습니다(누락·중복 0). GT보다 낮은 단계를 낸 프레임은 3개입니다([`docs/report_step5_risk_integration.md`](docs/report_step5_risk_integration.md)).
- 실측 9개 bag(3,830스캔)을 같은 시스템으로 처리했고, 8개 bag은 스캔 누락 0, 1개(S08)는 시작 직후 2스캔 누락입니다([`docs/report_step11_real_integration.md`](docs/report_step11_real_integration.md)).

**학습 LiDAR 모델 v1** ([`training/lidar/release/notes.md`](training/lidar/release/notes.md), 원본 홀드아웃 63프레임)

| | 팀 방식 (학습 없음) | A. 군집 + 분류기 | B. 3D 검출기 |
|---|---|---|---|
| 종류까지 맞힘 | 종류 모름 | 96.2 % | 94.3 % |
| 3D 박스 IoU ≥ 0.5 | 37.7 % | 37.7 % | 83.8 % |
| 프레임당 잘못된 후보 | 16.7 | 1.6 | 2.6 |

**실측 디지털 트윈 v8.1** ([`simulation/isaac/real/verify/report_v8_1.md`](simulation/isaac/real/verify/report_v8_1.md)):
카메라 사람 재현율 / 정밀도 0.855 / 0.882, LiDAR 사람 재현율 / 정밀도 95.9 % / 94.4 %, bag 형식(토픽·메시지 수·타임스탬프)은 원본과 같습니다.

**NUC 실시간 실행** ([`demo/README.md`](demo/README.md)): 2차 데이터에서 LiDAR 짝 영상을 먼저 처리하게 한 뒤 실시간 배속의 퓨전 비율이 42–59 %에서 90–97 %로 올랐습니다(S06·S09·S10, 2026-12-06).

## 모델 릴리스

가중치는 저장소가 아니라 이 저장소의 [GitHub 릴리스](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases)로 배포합니다(2026-12-15 API 확인).

| 태그 | 공개일(한국 시간) | 들어 있는 파일 |
|---|---|---|
| [`model-v3-20261129`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v3-20261129) (Latest) | 2026-11-29 | `yolo26s_capstone_v3_20261129.pt`, `yolo26s_capstone_v3_20261129_openvino960.zip`, `lidar_cluster_cls_v2.1_20261126.pt`, `lidar_det_v2.1_20261126.pt`, `lidar_models.py` |
| [`model-v2.1-20261126`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v2.1-20261126) | 2026-11-26 | `yolo26s_capstone_v2.1_20261126.pt`, `yolo26s_capstone_v2.1_20261126_openvino960.zip`, LiDAR v2.1 모델 A/B, `lidar_models.py` |
| [`model-v2-20261126`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-v2-20261126) | 2026-11-26 | v2 YOLO·LiDAR 모델(v2.1로 대체됨) |
| [`model-lidar-20261108`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-lidar-20261108) | 2026-11-08 | `lidar_cluster_cls_20261108.pt`(A), `lidar_det_20261108.pt`(B), `lidar_models.py` |
| [`model-yolo26s-varied-20261104`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-yolo26s-varied-20261104) | 2026-11-04 | `yolo26s_capstone_varied_20261104.pt`, `rt_yolo_lidar_fast.py` |
| [`model-yolo26s-20261104`](https://github.com/Capstone-Design-Crane-ROS2/Hanhwa-Ocean-Goliath-Crane/releases/tag/model-yolo26s-20261104) | 2026-11-04 | `yolo26s_capstone_20261104.pt`, `rt_yolo_lidar.py`, `rt_yolo_lidar_fast.py` |

NUC 카메라 노드는 `model-v3-20261129`의 OpenVINO 모델을 씁니다. 버전별 학습 데이터와 차이는 [`training/yolo/README.md`](training/yolo/README.md), [`training/lidar/README.md`](training/lidar/README.md)에 있습니다.

## 저장소에 없는 것

| 항목 | 받는 곳 |
|---|---|
| 원본 ROS 2 bag(1차 2026-10-09, 2차 2026-11-22, 실측 2026-11-19) | 팀 공유 위치. NUC에서는 `/srv/capstone_data/` 아래에 둡니다 |
| 모델 가중치(`.pt`, OpenVINO) | 위 GitHub 릴리스 |
| 학습 데이터셋, 학습 결과(`runs/`), 로그 | 저장소에 넣지 않습니다(`.gitignore`). 각 학습 README의 파이프라인으로 다시 만듭니다 |
| Isaac Sim 에셋, 장면 파일, 녹화 결과 | `simulation/isaac/README.md`의 "처음 한 번 준비"로 받거나 만듭니다 |
| NUC 실행 환경(`~/venv_camera`, `~/capstone_rt`, 바탕화면 바로가기) | 저장소 밖에 있습니다. 시연 창의 bag 압축 사본은 `demo/copy_to_ssd.py`로 만듭니다 |
