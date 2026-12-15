# 시연 실행 창 (demo/)

발표장에서 NUC를 원격 접속(Chrome Remote Desktop)으로 띄워 보여 주는 시연용 창입니다.
처음 보는 사람도 **창 열기 → 장면 고르기 → 시작 → 정지**만으로 쓸 수 있게 만들었습니다.

## 여는 방법 (터미널 한 줄)

```bash
~/Hanhwa-Ocean-Goliath-Crane-fusion/demo/crane_demo.sh
```

`crane_demo.sh`는 ROS 2 Humble 환경을 불러오고, `ROS_DOMAIN_ID`가 비어 있으면 11로 정한 뒤
`demo/crane_demo.py`(시스템 python3 + PyQt5)를 엽니다. 원격 접속 세션의 터미널에서 실행하면
창은 그 원격 화면(team1 세션의 DISPLAY)에 뜹니다.

바탕화면 바로가기 `~/Desktop/골리앗크레인_시연.desktop`(저장소 밖)도 같은 `crane_demo.sh`를 실행합니다.
더블클릭했는데 열리지 않거나 "신뢰하지 않는 실행기"라고 나오면 아이콘 오른쪽 클릭 →
"실행 허용(Allow Launching)"을 누릅니다. 바로가기로 열면 터미널이 없어 출력이 보이지 않으므로,
문제가 있을 때는 위 한 줄 명령으로 터미널에서 열거나 `~/capstone_rt/demo_logs/`의 창 로그를 봅니다.

## 장면 bag을 SSD에 압축해 두기 (처음 한 번)

USB 디스크는 초당 45–50 MB에서 더 빨라지지 않아 5 GB 장면을 읽는 데 약 110초가 걸립니다(2026-12-10 측정).
그래서 목록의 장면 24개를 NUC 내장 SSD에 **무손실 압축(zstd)** 해 두고, 시작할 때 메모리(`/dev/shm`)로 풀어 재생합니다.
영상과 점군은 녹화한 바이트 그대로입니다(파일마다 sha256 확인).

```bash
~/Hanhwa-Ocean-Goliath-Crane-fusion/demo/copy_to_ssd.py            # 목록의 장면 전부 (원본 38.6 GB → 약 28 GB)
~/Hanhwa-Ocean-Goliath-Crane-fusion/demo/copy_to_ssd.py --list     # 장면, 크기, SSD에 있는지
~/Hanhwa-Ocean-Goliath-Crane-fusion/demo/copy_to_ssd.py --remove   # SSD 복사본 지우기
```

- 복사본은 `~/capstone_rt/bag_cache/` 아래에 `/srv/capstone_data`와 같은 경로로 생깁니다.
  파일마다 `<파일>.zst`와 이름·크기·sha256을 적은 `manifest.json`이 있습니다.
- 압축한 뒤 다시 풀어 sha256이 모두 맞아야 복사본으로 칩니다. 작업 중에는 `.partial` 폴더에 씁니다.
- SSD 여유 공간이 10 GB 아래로 내려가게 되면 복사하지 않고 알려 줍니다.
- 복사본이 없는 장면은 예전처럼 USB에서 미리 읽은 뒤 재생합니다(약 50 MB/s).
- 풀어 둔 장면은 창마다 `/dev/shm/crane_demo_<uid>/<pid>/`에 있고, 창을 닫으면 지웁니다.
  꺼진 창이 남긴 폴더는 다음에 여는 창이 지웁니다.

## 화면

- **시작 화면**: 크레인 3D 회전 영상(`demo/hero_view.py`, 프레임은 `demo/assets/hero/`, 만드는 코드는
  `demo/hero_scene/`, `demo/make_hero.py`). 시작을 누르면 멈추고, RViz가 닫히면 다시 돕니다.
- **위험 단계 칸 (가장 큼)**: 대기 / 준비 중 / 정상(초록) / 주의(노랑) / 경고(빨강) / 점검 필요(보라).
  주의·경고일 때는 원인 물체, 크레인 앞면까지 거리, 충돌까지 시간(알 때)을 함께 보여 줍니다.
- **진행 막대**: 재생 위치 (위험 판단 결과의 센서 시각 기준).
- **상태 문구**: 준비 중(압축 풀기 %) / 실행 중 / 정지 중 / 끝 / 오류 원인.
- **장면 목록 (오른쪽)**: 1차 시뮬레이션 / 2차 시뮬레이션 / 실측 제목 아래 시나리오마다 1개씩 24개.
  처음에는 "트럭 횡단"이 골라져 있습니다. 데이터 종류는 장면에서 자동으로 정해집니다.
- **시작 / 정지 버튼**: 준비하는 동안 버튼 안에서 골리앗 크레인 애니메이션이 돕니다(`demo/crane_button.py`).
- 재생 배속(기본값 = 그 bag의 실시간 배속), 반복 재생(실시간 길이 10초 미만이면 켬), 카메라 인식,
  퓨전, RViz는 장면에 맞는 기본값을 씁니다.

## 시작을 누르면

1. 같은 ROS 도메인에서 다른 프로그램이 센서·위험 토픽을 내보내고 있으면 시작하지 않고 알려 줍니다.
2. 장면을 메모리로 풉니다(5–6 GB 장면 약 7–9초). 복사본이 없으면 USB에서 한 번 읽습니다.
3. 평소와 같은 `launch/crane_safety.launch.py`를 실행합니다. 실행 창만 다음을 더 넘깁니다.
   - `stagger_s:=1`: 프로그램을 한꺼번에 띄우지 않고 차례로 띄웁니다(LiDAR 노드 0.3초 간격, 위험 1.5초,
     카메라 2초, 퓨전 3초, 오버레이 3.5초, RViz 5초). 동시에 띄울 때 NUC가 꺼진 일이 있었습니다(12/10 3회).
   - `bag_ready_file:=...`: 카메라 인식이 준비됐다는 출력("/rgb -> /camera/detections")이 나오면 창이 이 파일을
     만들고, 재생기가 그때 재생을 시작합니다(`bag_delay_s`는 최대 대기 시간). 보통 5–10초입니다.
   - `rviz_prefix:=~/capstone_rt/vgl/rviz_gpu.sh`: 이 파일이 있고 `/dev/dri/renderD128`을 쓸 수 있으면 RViz를
     VirtualGL(EGL)로 Intel 내장 GPU에서 그립니다. rviz2 CPU가 109 %에서 17 %로 줄었습니다(12/10, 트럭 횡단).
     VirtualGL 3.1.3은 설치하지 않고 .deb를 `~/capstone_rt/vgl/root/`에 풀어 씁니다.
   - 시뮬레이션: params_file(1차 `dataset_20261009.yaml`, 2차 `dataset_20261122.yaml`),
     카메라 + 퓨전 + 오버레이(`enable_overlay:=true`), RViz.
   - 실측: `real_20261119.yaml`과 `tools/run_real_bags.sh`의 토픽·TF 설정에 더해 카메라 + 퓨전 + 오버레이도 켭니다.
     `/camera/camera/color/camera_info`를 `/camera_info`로 바꾸고, `camera_color_optical_frame → camera_A`,
     `livox_frame → OS1_A` 정적 TF를 더합니다. `lidar_merge_360`의 `tolerance_ms`는 22 ms입니다.
4. 카메라 + 퓨전에서는 다음 두 설정도 넘깁니다. `ros2 launch`를 직접 실행하면
   그대로 기본값입니다(`/fusion/objects`와 평가 수치는 바뀌지 않음).
   - `fusion_overrides:=max_wait_s:=0.75`: 퓨전 노드가 한 프레임의 나머지 절반(카메라 또는 LiDAR 결과)을
     기다리는 시간(기본 0.5초). 원격 화면 시연 구성에서 LiDAR 경로 지연이 p95 0.42초, 최대 0.50초까지
     나와(2026-12-07) 0.5초면 늦은 프레임이 노랑(camera_only)으로 바뀌었습니다.
   - `overlay_overrides:=stabilize:=true`: 오버레이 화면 안정화(`fusion/overlay_hold.py`).
     - full이 아닌 프레임(camera_only, lidar_only)에서는 직전 full 프레임의 fused 물체를 0.5초까지 이어 그립니다.
       흐린 초록, 얇은 선, 이름 뒤에 "(held)"가 붙습니다. 같은 물체(같은 LiDAR 추적 번호, 또는 겹치는 상자)의
       이번 프레임 표시는 빠집니다.
     - timeout 프레임은 직전 화면을 다시 보여 주고, 아래에 작게 "timeout - previous image"라고 씁니다.
     - 재생 시작 뒤 첫 2초는 "준비 중"을 보여 줍니다. 반복 재생으로 처음으로 돌아갈 때는 다시 띄우지 않고 이어 그린 물체만 지웁니다(경고 장면 bag은 3.9초짜리라 약 1.5초마다 반복됨).
5. 실행 창은 화면 오른쪽, RViz는 나머지 영역에 놓입니다. RViz는 왼쪽에 카메라 영상(인식 결과와 위험 단계 띠),
   오른쪽에 크레인을 따라가는 3차원 화면입니다(`config/rviz/crane_demo.rviz`를 화면 크기에 맞춰
   `demo/runtime/`에 복사해 씀). 3차원 화면은 카메라 화각의 2.56배 넓이로 보입니다(`VIEW_ZOOM_OUT`).
   3차원 화면에는 물체 점, 물체 상자, 크레인 앞면 선만 그리고 배경 점군
   (`/lidar/points_preprocessed`, 프레임당 약 4만 7천 점)은 끕니다. 실측에서는 배경 점군을 켭니다.

## 창을 열 때 미리 하는 일

카메라 인식의 첫 실행이 느리지 않도록, 창을 열면 torch·OpenVINO·OpenCV 라이브러리와 모델 파일(약 1.4 GB)을
낮은 우선순위(`nice 19`, `ionice -c 3`)로 한 번 읽어 디스크 캐시에 올립니다.

## 2차 데이터의 카메라 처리 (LiDAR 짝 영상 우선)

2차 데이터는 카메라 30 Hz, LiDAR 10 Hz라서 영상 3장 중 스캔과 시각이 같은 1장에서만 퓨전이 됩니다.
2차 설정(`config/system/dataset_20261122.yaml`)은 카메라 노드에 `sync_topic: /lidar/merge_sync`를 주어
이 짝 영상을 먼저 처리하게 합니다(`camera/frame_picker.py`). 실시간 배속에서 퓨전 비율이
42–59%에서 90–97%로 올랐습니다(S06·S09·S10, 2026-12-06).

- 재생 시작 직후 약 1초 동안은 LiDAR 짝 정보가 늦게 와서 카메라 처리 지연이 최대 약 300 ms까지 늘어납니다.
  그 뒤에는 고치기 전보다 짧습니다(p95 73–85 ms, 고치기 전 83–96 ms).
- 2차에서는 짝 영상을 우선 처리하므로 오버레이 갱신이 약 10 Hz로 낮아집니다(고치기 전 21–23 Hz).
  대신 오버레이에 나오는 프레임은 거의 모두 퓨전된 프레임입니다.
- 1차와 실측 설정에는 이 항목이 없어 동작이 그대로입니다.

## 기록 (`~/capstone_rt/demo_logs/`)

12/7 01:07 시연 중 NUC가 리셋됐을 때 직전 상태가 디스크에 남지 않았습니다. 그래서 실행 창은 다음을 남깁니다.

- `<세션>_window.log`: 창의 로그(launch 출력, 상태 문구, 위험 단계 변화). 한 줄씩 바로 디스크에 씁니다.
- `<세션>_sysrec.jsonl`: `demo/sysrec.py`. 창을 연 때부터 닫을 때까지 1초마다 CPU, 코어별 주파수, 온도,
  스로틀링 카운터, iGPU, 메모리, 프로세스별 CPU를 씁니다. 항상 켜져 있습니다.
- `<세션>_sysrec_alert.txt`: 코어 100°C 이상 또는 스로틀링 급증일 때만 생깁니다(기록만 하고 실행은 멈추지 않음).

세션 이름은 창을 연 시각(`20261207-091500`)이고, 최근 30개 세션만 남깁니다.

## 정지와 창 닫기

정지 버튼이나 창 닫기(실행 중이어도 됨)는 `ros2 launch`에 SIGINT(= Ctrl-C)를 보내 모든 노드를
끄고, 25초 안에 끝나지 않으면 프로세스 그룹에 SIGTERM, 그다음 SIGKILL을 보낸 뒤 남은 프로세스가
없는지 확인합니다. 창이 비정상 종료되면 launch가 SIGINT를 받습니다(PR_SET_PDEATHSIG).

## 기존 실행 방법

`ros2 launch launch/crane_safety.launch.py ...`는 그대로입니다. 새 인자는 모두 기본값이면 예전 동작입니다:
`enable_overlay`(기본 false), `fusion_overrides`, `overlay_overrides`(기본 빈 값 = 노드 기본값),
`bag_ready_file`(기본 빈 값 = `bag_delay_s`만큼 기다림), `stagger_s`(기본 0 = 한꺼번에), `rviz_prefix`(기본 빈 값).
