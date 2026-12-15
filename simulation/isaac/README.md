# simulation/isaac — Isaac Sim 4.2 디지털 트윈과 ROS bag 재현

팀이 받은 ROS bag의 장면을 **NVIDIA Isaac Sim 4.2**에서 다시 만들고, 원본과 같은 토픽·형식의 rosbag2로 녹화하는 코드입니다.
녹화한 bag은 원본과 같은 방식으로 재생할 수 있어서, 원본에 없는 조건(날씨, 시점, 접근 시나리오)의 시험과 YOLO·LiDAR 학습용 합성 데이터(`training/yolo`, `training/lidar`)에 썼습니다.

| 대상 | 원본 | 코드 위치 | 결과 |
|---|---|---|---|
| 1차 녹화 (2026-10-09) | 시뮬레이터 bag 35개 (S1a, S1b, S2, S4, S7) | 루트, `photoreal/` | 실사 장면, 원본과 같은 형식의 bag, 한국어 제어판 |
| 2차 녹화 (2026-11-22) | bag 10개 (S01–S10, 크레인 이동 S10 포함) | `b2/`, `photoreal/site_b2.py` | 원본 사진·LiDAR로 만든 현장, 메시지 시간표까지 같은 bag |
| 실측 녹화 (2026-11-19) | 실제 센서(RealSense D435i + Livox MID-360) bag 9개 | `real/` | 사람 13명의 궤적을 뽑아 Isaac 사람으로 바꾼 쌍둥이 bag |
| 위험 표시 | 접근 시나리오 3개(원본에 없음) | `risk_viz/` | 팀 위험 규칙을 적용한 오버레이 그림·영상 |

- bag은 ROS 2 Humble sqlite3 형식으로 직접 씁니다(`rosbag_io.py`, `real/bagio_real.py`). ROS 설치 없이 동작합니다.
- 이 폴더에는 **코드와 작은 설정 파일만** 있습니다. 에셋, 장면 파일, 녹화 결과, 검증 결과는 `.gitignore`로 막혀 있습니다.
- 개인 PC 경로는 저장소 기준 경로와 환경 변수로 바꿨고, 그 외 동작은 원래 코드와 같습니다.

## 주요 수치 (출처 그대로)

실측 쌍둥이 최종판 v8.1, [`real/verify/report_v8_1.md`](real/verify/report_v8_1.md):

| 항목 | v8.1 |
|---|---|
| 카메라 사람 재현율 / 정밀도 (IoU 0.5) | 0.855 / 0.882 |
| LiDAR 사람 재현율 / 정밀도 | 95.9 % / 94.4 % |
| bag 형식 (토픽·메시지 수·타임스탬프) | 원본과 같음 |

자세한 방법과 남은 한계는 `real/verify/format/report.md`, `real/verify/lidar/report.md`, `real/verify/camera/report.md`에 있습니다.
1차 녹화 재현에서 원본 LiDAR와 맞춘 설정(채널 128개, 최대 거리 120 m, 회전당 3600열, 메시지당 153,600점)은 아래 "LiDAR 설정"에 있습니다.

## 환경

| 항목 | 내용 |
|---|---|
| Isaac Sim | 4.2.0.2 (pip 설치), conda 환경 `env_isaacsim42`, Python 3.10 |
| 실행 kit | `isaac42_capstone.kit`. 기본 `omni.isaac.sim.python.kit`은 이 PC에서 시작 직후 죽어서(헤드리스 Vulkan 셰이더 오류, D3D12 확장 로딩 접근 위반) 경량 kit을 씁니다. `run_isaac.py`가 처음 실행될 때 `isaacsim/apps`에 복사합니다 |
| 분석 스크립트 | `training/yolo/venv` (Python 3.12, ultralytics 8.4.201, torch 2.11) + `PYTHONPATH=training/lidar/pylibs`(scipy, shapely) |
| Blender | 4.5.3 (NVIDIA 라이브러리에 없는 차량·장비 모델을 만들 때만) |
| GPU | 10 GB급 한 장. Isaac 프로세스는 한 번에 하나만 돌립니다(뷰어와 녹화, Isaac과 YOLO를 동시에 돌리면 메모리 부족으로 조용히 죽습니다) |

- Isaac 파이썬에는 `PYTHONPATH`를 비워 둡니다. `training/lidar/pylibs`의 scipy가 보이면 `omni.isaac.core` import가 실패합니다.
- Git Bash에서 Isaac을 실행할 때는 `PYTHONUTF8=1`(아니면 `omni.isaac.sensor`에서 cp949 오류)과 `OMNI_KIT_ACCEPT_EULA=YES`를 둡니다.
- **한국어 글꼴 설정**: `isaac42_capstone.kit`의 `app.font.customRegionFiles`를 이 폴더 `assets/fonts/korean_glyphs.txt`의 절대 경로로 바꿔야 제어판 한글이 보입니다(kit은 `isaacsim/apps`로 복사되므로 상대 경로를 쓸 수 없습니다). 글꼴은 Windows의 맑은 고딕(`C:/Windows/Fonts/malgun.ttf`)입니다.

## 경로 설정

| 환경 변수 | 기본값 | 쓰는 곳 |
|---|---|---|
| `CAPSTONE_BAGS_1ST` | `~/Downloads/rosbag_20261009/캡스톤디자인2_ROSbag_20261009` | 제어판의 원본 사진·영상(`photoreal/panel.py`) |
| `CAPSTONE_BAGS_2ND` | `~/Downloads/rosbag_20261122/캡스톤디자인2_ROSbag_2차_20261122` | `b2/` 전체, 제어판 |
| `CAPSTONE_BAGS_REAL` | `~/Downloads/rosbag_20261119/캡스톤디자인2_ROSbag_실측_20261119` | `real/` 전체 |
| `CAPSTONE_YOLO` | `<repo>/training/yolo` | 학습용 venv, `b2/perception.py`·`sim2real.py`의 YOLO 가중치 |
| `CAPSTONE_LIDAR` | `<repo>/training/lidar` | `pylibs`, LiDAR 모델(`release/`), 팀 체인 비교 |
| `RB_PY` | 없음 | `real/verify/format/run_verify.sh`: `rosbags` 패키지가 있는 별도 파이썬 |

1차 녹화 원본은 명령줄 `--data <폴더>` 또는 `--tar <파일>`로 줍니다. 셸 스크립트는 자기 위치에서 저장소 루트를 찾으므로 저장소 안에서는 환경 변수 없이 실행됩니다.

## 처음 한 번 준비

```bash
cd simulation/isaac
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUTF8=1
ISAAC_PY=~/anaconda3/envs/env_isaacsim42/python.exe
$ISAAC_PY photoreal/fetch_assets.py          # NVIDIA 공개 에셋을 a/ 아래로 받음 (인터넷 필요)
blender -b --python photoreal/blender_models.py -- a/models   # 텔레핸들러, 시저리프트, 승합차 등 직접 만든 모델
python photoreal/make_textures.py            # 바닥·외벽·선체 텍스처 (numpy만 사용)
$ISAAC_PY real/tools/fetch_people.py         # 실측 쌍둥이용 Isaac 사람 캐릭터 (a/people)
```

## 1차 녹화 재현 (루트 스크립트)

```bash
# 장면 파일: 원본 tar 또는 gt.json + bag 하나에서 scenes/<bag>.json, scenes/rig.json
python make_scenes.py --tar <rosbag_20261009.tar>
# 한 장면 녹화 → out/<bag>_isaac/ (bag_0.db3, metadata.yaml)
$ISAAC_PY run_isaac.py scenes/cap02_row_sweep_3p_1_50_s04_x005.0m_run01.json
# 모든 장면을 장면마다 별도 Isaac 프로세스로 녹화하고 원본과 비교 → out/compare/<bag>.txt, .png, out/summary.json
python run_all.py --data <풀어 둔 1차 릴리스 폴더>
# 비교 페이지 데이터 → out/report/index.json, bags/<bag>.json (report_page.html이 읽음)
python make_report.py --data <풀어 둔 1차 릴리스 폴더>
# 원본과 같은 폴더 구조로 내보내기 → release/ (bag 하드 링크, gt.json, bags.csv, 초록 박스 영상)
python make_release.py
# Isaac 없이 numpy 레이캐스트로 같은 형식의 bag (센서 자세·박스 위치 빠른 점검)
python preview_sim.py scenes/<bag>.json
```

자주 쓰는 `run_isaac.py` 옵션:

| 옵션 | 내용 |
|---|---|
| `--look photoreal|basic` | 실사 장면(기본) / 예전 큐보이드 장면 |
| `--snapshot out/snap/x.png` | 첫 카메라 화면만 저장하고 종료 |
| `--view` | 한국어 제어판으로 보기(시나리오 전환, 시점, 날씨 11종, 시각, GT 박스, LiDAR 점, 재생 배속, 물리 점검, 원본 비교, 녹화) |
| `--stream --http-port 8212 --signal-port 49101 --media-port 48101` | WebRTC로 원격 보기 (`exts/`의 WebRTC 확장 필요) |
| `--risk-live`, `--risk-overlay JSON`, `--risk-video DIR` | 위험 구역 표시 |
| `--pr-set NAME=VALUE`, `--rtx KEY=VALUE` | `photoreal/scene_build.py` 상수, RTX 설정 바꿔 실험 |

### LiDAR 설정 (`lidar_configs/OS1_REV6_128ch10hz3600res_capstone.json`)

원본 `/point_cloud_A`를 분석해 맞춘 값입니다.

| 항목 | 원본 데이터 | Isaac 4.2 설정 |
|---|---|---|
| 채널 / 고도각 | 128개, −21.48°~+20.93° | OS1 REV6 128ch와 0.012° 이내로 일치 |
| 최대 거리 | 119.8 m | REV6 `farRangeM` 120 |
| 수평 해상도 | 열 간격 0.1°, 메시지당 1200열 | `reportRateBaseHz` 36000 (회전당 3600열) |
| 반사 수 | 1 (128 × 1200 = 153,600점) | `maxReturns` 1 |

- 녹화 프로토콜: 30 Hz, 안정화 30프레임 + 측정 30프레임, 카메라 프레임마다 LiDAR 120° 섹터.
- 토픽: `/point_cloud_A` `/rgb` `/camera_info` `/tf_static` `/clock` `/eval/ground_truth` `/eval/scene_info`.
- 카메라는 1920×1080, fx = fy = 951.13, 왜곡 없음입니다. `/tf_static`의 camera_A 회전은 USD 카메라 규약(−Z 앞, +Y 위)이라 다른 도구에서는 ROS 광학 좌표계로 바꿔야 합니다.

## 2차 녹화 재현 (`b2/`)

```bash
# 원본 bag에서 화면·GT·LiDAR 추출 → 빈 배경 사진 → 현장 메시 → 장면 파일
python b2/extract.py
python b2/plate.py
python b2/env.py
python b2/make_scenes_b2.py
# 원본 메시지 시간표(순서·스탬프·빠진 프레임) → b2/sched/ (끄려면 B2_NO_REPLAY=1)
python b2/schedule.py
# 측정 배경 LiDAR 모델 → b2/lidar_bg.npz (끄려면 B2_RAW_LIDAR=1)
$PY b2/lidar_bg.py
# 한 장면 / 전체 녹화 + 원본 비교 (out/compare_b2/)
$ISAAC_PY run_isaac.py scenes/capstone_b2_01_worker_steps_s00_yaw180_run01.json
$ISAAC_PY b2/record_all.py
# 원본과 메시지 단위 대조, 참고 영상, 걷기 근접 비교, sim-to-real, 팀 인식 결과
$PY b2/crosscheck.py
$PY b2/ref_video.py
$PY b2/walk_clip.py
PYTHONPATH=$CAPSTONE_LIDAR/pylibs $PY b2/sim2real.py
PYTHONPATH=$CAPSTONE_LIDAR/pylibs $PY b2/perception.py
```

여기서 `PY`는 `training/yolo/venv/Scripts/python.exe`입니다.

| 항목 | 1차 | 2차 |
|---|---|---|
| 현장 | 크레인 면 x 398.9 (격납고·선체 블록, 모델링) | 크레인 면 x 156 (원본 사진·LiDAR로 만든 현장) |
| LiDAR 메시지 | 120° 섹터 × 30 Hz (153,600점) | 한 바퀴 × 10 Hz (460,800점) |
| 카메라 | 2~3스텝마다 | 매 스텝(30 Hz), 안정화 60프레임 |
| 크레인 | 고정 | S10에서 +x로 0.45 m/s 이동 (`/tf` 매 스텝, GT `crane_travel_m`) |

`b2/perception.py`·`sim2real.py`는 팀 YOLO(`training/yolo/release_model/yolo26s_capstone_varied_20261104.pt`)와 LiDAR 검출기(`training/lidar/release/lidar_det_20261108.pt`)를 읽습니다. 두 파일은 GitHub 릴리스(`model-yolo26s-varied-20261104`, `model-lidar-20261108`)에서 받아 그 위치에 둡니다.

## 실측 녹화 디지털 트윈 (`real/`)

실제 센서 bag 9개(S01–S09, 13명)를 Isaac으로 다시 만듭니다. 카메라 화면의 사람은 Isaac 캐릭터로, LiDAR의 사람 반사점은 Isaac 레이캐스트로 바꾸고, 나머지(배경, 메시지 순서, QoS, 스탬프)는 원본과 같게 둡니다.

1. **좌표계와 리그 자세**
   ```bash
   python real/make_rig.py                 # real/rig_real.json (지면 = z 0, x = 카메라 앞)
   ```
   녹화 초반에 리그가 움직인 구간의 자세는 `real/tools/`의 추정 도구(LiDAR ICP `icp_pose.py`·`icp_track*.py`, 조감도 정합 `yaw_track.py`, 분필선 맞춤 `cam_pose_track.py`·`line_pose.py`·`line_refine.py`)로 구했고, 그 결과를 정리한 `real/rig_pose.json`이 저장소에 있습니다. 도구들의 중간 결과(`real/tools/*.json`)는 넣지 않았습니다.
2. **사람 궤적** (`real/tracks/`, YOLO26m-pose + BoT-SORT + LiDAR 군집 + 칼만 평활)
   ```bash
   cd real/tracks
   $PY det.py; $PY lidar_cache.py; $PY tracklets.py; $PY embed.py
   ./run_all.sh                            # lc2 → ident → assign → fuse → output → people → verify → bevplot
   cd ../..
   $PY real/refine_tracks.py               # → real/tracks_refined/Sxx.json
   $PY real/extra_tracks.py                # LiDAR 전용 사람(L01..) 추가. refine 뒤에 반드시 다시 실행
   ```
3. **배경 사진과 현장 메시** (`real/site/`)
   ```bash
   $PY real/site/plate.py; $PY real/site/seg_plate.py; $PY real/site/early_plate.py; $PY real/site/plate_scen.py
   $PY real/site/build_sites.py
   ```
4. **사람 색 보정**: `real/calib_people.py` → `real/characters.json`, `real/tools/calib_colors.py Sxx` → `real/characters_scen.json`
5. **렌더와 bag 조립**
   ```bash
   bash real/run_all_real.sh [S01 ...]     # run_real.py(Isaac 렌더) → make_bag.py → out/real_bags/<시나리오>/<bag>/bag
   bash real/render_all_real.sh S08        # 렌더만 (RTX LiDAR가 가끔 죽어서 --resume으로 최대 8번 재시도)
   bash real/final_v8_1.sh                 # 최종 v8.1에서 다시 만든 S03 S06 S07 S08
   ```
   `make_bag.py`는 bag 옆에 프레임별 Isaac 사람 박스 `labels_isaac.json`을 씁니다(`training/yolo/build_real19.py`가 정확 라벨로 사용).
6. **독립 검증** (`real/verify/`)
   ```bash
   bash real/verify/verify_v8_1.sh         # v8.1 카메라(camera)·LiDAR(lidar) 재검증, 기본 S03 S07 S08 (SC="..."로 바꿈)
   RB_PY=<rosbags가 있는 python> bash real/verify/format/run_verify.sh [S01 ...]   # bag 형식(format) 검증
   ```

## 위험 표시 (`risk_viz/`)

```bash
python risk_viz/make_approach_scenes.py     # 사람·지게차·트럭 접근 장면 3개 (원본에 없음) → scenes/cap9x_*.json
python risk_viz/risk_eval.py                # 팀 위험 규칙(주의 5 m / 경고 2 m, TTC 6 s / 3 s) 적용 → risk_viz/risk_all.json
$ISAAC_PY risk_viz/render_all.py            # 위험 구역 오버레이 스냅샷
python risk_viz/compose.py; python risk_viz/compose_video.py
```

## 입력과 출력

| 단계 | 입력 (git 제외) | 출력 (git 제외) |
|---|---|---|
| 장면 생성 | 원본 bag의 `gt.json`, `/tf_static`, `/camera_info` | `scenes/*.json` |
| 녹화 | 장면 파일, 에셋 `a/` | `out/<bag>_isaac/`, `out/compare*/` |
| 2차 현장 | 2차 원본 bag | `a/env_b2/`, `b2/frames/`, `b2/sched/`, `b2/lidar_bg.npz` |
| 실측 쌍둥이 | 실측 원본 bag, 사람 궤적 | `real/tracks*/`, `real/site/*.npz|png`, `out/real/`, `out/real_bags/` |
| 검증 | 원본 bag, Isaac bag | `real/verify/*/` 결과 json, 표, 그림 |

저장소에 없지만 파이프라인이 읽는 작은 입력: `b2/crane_sensor_vox.npy`(크레인에 붙은 구조물 복셀, `b2/env.py`·`lidar_model.py`), `real/site/hoop_mask.png`(농구대 가림 마스크, `make_bag.py`·`refine_tracks.py`). 둘 다 한 번 만든 데이터 파일이라 이 폴더의 스크립트로는 다시 만들 수 없습니다.

## 파일 목록

**루트**

| 파일 | 내용 |
|---|---|
| `run_isaac.py` | 장면을 Isaac Sim 4.2로 만들고 RTX LiDAR·카메라로 원본과 같은 형식의 bag 녹화, `--view` 제어판, 스냅샷, 위험 표시 |
| `scene_lib.py` | 장면 형식, 녹화 프로토콜, GT 메시지 (Isaac 실행과 numpy 미리보기 공용) |
| `rosbag_io.py` | rosbag2(sqlite3) 읽기·쓰기와 CDR 직렬화 |
| `make_scenes.py` | 1차 릴리스 → `scenes/<bag>.json`, `scenes/rig.json` |
| `run_all.py` | 전체 장면을 장면별 Isaac 프로세스로 녹화하고 원본과 비교 |
| `compare_bags.py` | 원본과 새 bag 비교(토픽, 형식, tf, 박스별 LiDAR 점 수, 조감도 PNG) |
| `make_report.py`, `report_page.html` | 원본과 Isaac을 나란히 보는 비교 페이지(데이터 생성, 보기) |
| `make_release.py` | 재녹화 bag을 원본 릴리스와 같은 폴더 구조로 내보내기 |
| `preview_sim.py` | Isaac 없는 numpy 레이캐스트 미리보기 bag |
| `isaac42_capstone.kit` | Isaac 4.2 경량 실행 설정(D3D12, 한국어 글꼴) |
| `assets.example.json` | 큐보이드 대신 쓸 USD 모델 매핑 예시(`--assets`) |
| `assets/fonts/korean_glyphs.txt` | 제어판 한글 글리프 목록(KS X 1001 완성형 2,350자 + 자모, 기호) |
| `lidar_configs/OS1_REV6_128ch10hz3600res_capstone.json` | 원본에 맞춘 RTX LiDAR 프로필 |
| `lidar_configs/dense_people_capstone.json` | 실측 쌍둥이의 사람 반사점용 고밀도 LiDAR 프로필 |

**`photoreal/` (실사 장면과 제어판)**

| 파일 | 내용 |
|---|---|
| `scene_build.py` | 1차 실사 장면(바닥, 격납고, 선체, 조명, NVIDIA·Blender 모델 배치) |
| `site_b2.py` | 2차 현장(원본 사진·LiDAR 기반 메시, 크레인 이동) |
| `panel.py` | 한국어 제어판 |
| `ko_ui.py`, `ko_ui.json` | Isaac 기본 패널 한국어 표시, 번역표 |
| `walk.py` | 작업자 캐릭터 걷기 동작(Isaac 걷기 애니메이션 리타깃) |
| `fetch_assets.py` | NVIDIA 공개 에셋 내려받기 |
| `blender_models.py` | NVIDIA 라이브러리에 없는 차량·장비 Blender 모델 → USD |
| `make_textures.py` | 바닥·외벽·선체 반복 텍스처 |
| `build_ground.py` | 원본 화면 역투영(IPM)으로 바닥 텍스처 |
| `fit_hull.py` | 선체 블록 형상을 원본 실루엣에 맞춤 |
| `sun_search.py`, `sun_search2.py` | 태양 방향 격자 탐색(물체 밝기, 그림자) |
| `look_trials.py`, `calib_stats.py` | 조명·색 후보 렌더 점수, 영역 평균색 비교 |
| `demo_tour.py` | `--demo`: 제어판 자동 시연(영상 촬영용) |
| `ui_selftest.py` | `--ui-test`: 제어판 자동 조작, 깜빡임·미번역 문구 점검 |
| `record_then_view.py`, `reopen_view.py` | GPU 하나로 뷰어와 녹화를 번갈아 실행, 다른 현장으로 뷰어 다시 열기 |

**`b2/` (2차 녹화)**

| 파일 | 내용 |
|---|---|
| `extract.py` | 원본 2차 bag에서 첫 화면·GT·시간별 프레임·누적 LiDAR 추출 |
| `plate.py` | 정지 카메라 프레임 중앙값으로 빈 배경 사진 |
| `env.py` | 원본 LiDAR·카메라로 현장 기하(바닥 메시, 구조물 타일, 복셀) |
| `make_scenes_b2.py` | 2차 장면 파일(리그, 시작 시각, S10 크레인 주행) |
| `rig_b2.json` | 2차 센서 리그 |
| `schedule.py` | 원본 bag 메시지 시간표 → `b2/sched/` |
| `record_all.py` | 2차 전체 녹화와 원본 비교 |
| `snap_all.py` | 첫 화면 스냅샷을 원본 옆에 |
| `calib.py` | 바닥·구조물 색 보정 |
| `lidar_bg.py` | 원본 LiDAR 빔별 배경 모델 → `lidar_bg.npz` |
| `lidar_model.py` | 2차 LiDAR 센서 모델(배경은 측정값, 물체는 Isaac) |
| `lidar_eval.py`, `apply_lidar_model.py` | 센서 모델 오프라인 확인, 녹화된 bag에 적용 |
| `noisefloor.py` | 원본 정지 장면 프레임 간 차이(재현 상한) |
| `crosscheck.py` | 원본과 메시지 단위 대조 |
| `summary.py` | 비교 결과 요약(토픽 수, 박스별 LiDAR 점) |
| `ref_video.py`, `ref_video_params.json` | 원본 참고 영상과 같은 형식의 카메라 영상 |
| `compare_video.py` | 원본(위)·Isaac(아래) 비교 영상 |
| `walk_clip.py` | 걷는 작업자 근접 비교 영상 |
| `crops.py`, `veh_compare.py`, `veh_snap.py` | 물체·차량 잘라 비교(PSNR, 평균색) |
| `gt_yaw.py` | 원본 GT의 물체별 방향·속도 변화 |
| `regen_gt.py` | Isaac bag의 GT 메시지 다시 쓰기 |
| `sharp_test.py` | 렌더러 설정별 선명도 비교 |
| `sim2real.py` | 원본 대비 도메인 차이(FID/KID, YOLO, LiDAR 검출기) |
| `perception.py` | 팀 YOLO·LiDAR·센서융합을 bag에 돌려 GT와 비교(영상, json) |
| `big_vehicles.py` | 클래스가 없던 대형 차량을 팀 모델이 보는지 확인 |

**`real/` (실측 녹화 쌍둥이)**

| 파일 | 내용 |
|---|---|
| `bagio_real.py` | 실측 bag 바이트 단위 읽기·쓰기(livox CustomMsg 포함) |
| `test_bagio_real.py` | `bagio_real.py` 자체 시험(원본 읽기 전용) |
| `make_rig.py`, `rig_real.json` | 실측 녹화 월드 좌표계와 센서 리그 |
| `rig_pose.json` | 리그가 움직인 구간의 시간별 자세(yaw, 이동) |
| `refine_tracks.py` | 궤적 정제(존재 구간, LiDAR 자유 공간 검사, 카메라 근거, 박스 맞춤) |
| `extra_tracks.py` | LiDAR에만 보이는 사람 추가 |
| `people_isaac.py` | 사람별 Isaac 캐릭터(옷 색, 키, 덧옷, 쪼그림 자세) |
| `characters.json`, `characters_scen.json` | 사람별 캐릭터 설정, 시나리오별 색 보정 |
| `calib_people.py` | 옷 알베도 보정 |
| `run_real.py` | Isaac 렌더(원본 카메라 스탬프마다, 스캔마다 고밀도 RTX LiDAR 3회) |
| `make_bag.py` | Isaac 결과로 원본과 같은 bag 조립, `labels_isaac.json` |
| `render_fit.json` | 마지막 렌더 박스로 구한 위치 보정(v8.1, `tools/render_fit.py`) |
| `run_all_real.sh`, `render_all_real.sh` | 전체 렌더 + bag / 렌더만(재시도) |
| `final_v7.sh`, `final_v7b.sh`, `final_v8.sh`, `final_v8_1.sh` | 판별 최종 빌드 기록(v8.1이 최종) |
| `site/plate.py`, `seg_plate.py`, `early_plate.py`, `plate_scen.py` | 빈 배경 사진(최종 자세, 구간별, 초기 자세, 시나리오별) |
| `site/build_site.py`, `build_sites.py` | 화면 공간 현장 메시 |
| `site/early_pose.json`, `r1_pose.json`, `r2_pose.json` | 리그 자세 구간별 카메라 자세 |
| `tools/icp_pose.py`, `icp_track.py`, `icp_track2.py`, `icp_check.py` | LiDAR ICP로 리그 자세 추정·확인 |
| `tools/yaw_track.py`, `cam_pose_track.py`, `line_pose.py`, `line_refine.py`, `view_warp.py`, `pose_check.py` | 조감도 정합·분필선으로 리그 자세 추정, 확인 |
| `tools/calib_colors.py` | 최신 렌더로 시나리오별 색 보정 |
| `tools/render_fit.py` | 렌더 박스와 원본 박스 비교 → `render_fit.json` |
| `tools/fetch_people.py`, `inspect_char.py` | Isaac 사람 캐릭터 받기, 구조 확인 |
| `tools/diag_people.py`, `squat_height.py`, `lag_quick.py`, `track_iou.py` | 사람별 진단, 쪼그림 높이, 화면 지연, 궤적 IoU |
| `tools/bag_pair.py`, `bev_pair.py`, `crop_strip.py`, `snap_pair.py` | 원본·Isaac 나란히 보기(프레임, 조감도, 잘라내기, 스냅샷) |
| `tracks/common.py` | 궤적 공통(경로, 리그, 투영) |
| `tracks/det.py`, `meas.py` | 카메라 검출(YOLO26m-pose + BoT-SORT), 지면 측정 |
| `tracks/lidar_cache.py`, `lidar_clusters.py`, `lc2.py` | LiDAR 지상 점 캐시, 정적 배경 제거·군집 |
| `tracks/tracklets.py`, `tracker.py`, `link.py` | 트랙릿 분할, 월드 추적, 조각 연결 |
| `tracks/embed.py`, `ident.py`, `assign.py` | 겉모습 특징, 신원 분류(LDA), 제약 할당 |
| `tracks/proto.json`, `overrides.json` | 신원 학습용 대표 트랙릿, 수동 수정 31건 |
| `tracks/fuse.py`, `smooth.py`, `build.py`, `output.py` | 카메라·LiDAR 융합, RTS 평활, 20 Hz 샘플, 시나리오별 json |
| `tracks/people.py` | 사람별 키·옷 색·설명·대표 사진 → `people.json` |
| `tracks/verify.py`, `viz.py`, `bevplot.py`, `inspect_tracks.py` | 재투영 검증, 그림 |
| `tracks/chain_sheet.py`, `tl_sheet.py`, `tl_strip.py`, `strip.py`, `strip_tid.py`, `fill_readme.py` | 신원 수동 확인용 시트, 보고서 채우기 |
| `tracks/run_all.sh` | 검출 이후 궤적 전체 실행 |
| `verify/verify_v8_1.sh`, `report_v8_1.md` | v8.1 재검증 실행, 최종 보고서 |
| `verify/format/*` | bag 형식 독립 검사(자체 파서 `verify_bag.py`, `rosbags` 교차 확인, 시간 정렬, 라벨 확인), `report.md` |
| `verify/lidar/*` | LiDAR 비교(`compare.py`, `analyze.py`, 팀 체인 `team_variant.py`, 유령 점 조사 `probe*.py`, 판별 실행 `run_v*.sh`), `report.md` |
| `verify/camera/*` | 카메라 비교(`vc.py` 검출, `analyze.py`, `tables.py`, 판별 비교 `compare.py`, 지연 `lag.py`), `report.md` |
| `verify/main/pair_frames.py` | 원본·Isaac 프레임 쌍 그림 |

**`risk_viz/` (위험 표시)**

| 파일 | 내용 |
|---|---|
| `make_approach_scenes.py` | 접근 장면 3개 만들기 |
| `risk_eval.py` | 팀 위험 규칙을 Isaac 장면에 적용 |
| `overlay.py` | `--risk-overlay` 위험 구역 프림 |
| `render_all.py` | 장면별 오버레이 스냅샷 |
| `compose.py`, `compose_video.py` | 스냅샷 주석·모음, 위험 시간축 영상 |

## 저장소에 넣지 않은 것

- 에셋: `a/`(NVIDIA·Reallusion 등에서 받은 USD, 텍스처, Blender 결과), `assets/`의 바닥 텍스처. `photoreal/fetch_assets.py`, `real/tools/fetch_people.py`, `blender_models.py`로 다시 만듭니다.
- `exts/omni.services.streamclient.webrtc-1.3.9`: NVIDIA WebRTC 확장 사본. 원격 접속용으로 `web/kit-player.js`에 `mediaIp` 옵션을 덧붙였던 것으로, 원격 보기(`--stream`)를 쓸 때만 필요합니다.
- 장면 파일 `scenes/`, 2차 `b2/frames/`·`b2/sched/`, 실측 `real/sched/`·`real/tracks/S0x.json`·`real/tracks_refined/`·`real/tracks/people.json`: 원본 bag에서 위 스크립트로 다시 만드는 데이터.
- 녹화 결과·렌더 프레임 `out/`, 내보낸 릴리스 `release/`, 검증 결과 데이터(`real/verify/**/*.json`, 표, 그림, 이전 판 폴더).
- `real/tracks/pylib/`(scipy, lap 패키지 사본), 모델 가중치(`real/*/models/`), 로그(`*.log`, `fetch_log*.txt`), 백업(`*.bak*`).
- 한 번만 쓰고 이미 적용된 패치(`b2/patch_panel.py`, `b2/patch_replay.py`).
