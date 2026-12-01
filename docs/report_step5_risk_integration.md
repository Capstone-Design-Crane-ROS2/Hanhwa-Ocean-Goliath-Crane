# 5단계. 크레인 위험 단계 판단 및 ROS2 전체 통합

> **요약**: 기존 `/lidar/objects`의 크레인 경계 거리·TTC로 NORMAL / CAUTION / WARNING / FAULT를 판단하는 `risk_node`를 구현해 `/risk/state`(JSON), `/risk/level`(UInt8), `/risk/markers`(RViz2)로 발행한다. `launch/crane_safety.launch.py` 하나로 LiDAR 체인 → 위험 판단(선택: YOLO·Fusion·bag·RViz2)을 실행한다. 45개 bag(1차 35, 2차 10) 재생에서 `/lidar/objects` 3,596프레임 전부에 위험 판단이 발행되었다(누락·중복 0). GT보다 낮은 단계를 낸 프레임은 3개(2차 S09 지게차 CAUTION 시작 0.4 s 지연)다.
>
> **주의**: 임계값은 **개발용 임시 기준이며 안전 기준이 아니다.** TTC는 크레인 앞면을 폭 제한 없는 평면으로, 크레인을 정지로 가정한 1차 지표다. 크레인 앞면 방향 실제 접근 데이터는 2차 데이터셋 S04(사람)·S09(지게차) 두 개이고 둘 다 CAUTION 구간에서 멈춘다. **WARNING 구간의 TTC와 실제 충돌 상황은 검증하지 않았다.** 크레인이 움직이는 S10은 현재 모델로 판단할 수 없다.

---

## A. 위험 단계 판단 기준

### A-1. 단계 정의 (개발용 임시값, `config/risk.yaml`)

| 단계 | 코드 | 객체별 조건 (하나라도 만족) |
|---|---|---|
| NORMAL | 0 | CAUTION·WARNING 조건 없음 |
| CAUTION | 1 | `ttc_status = valid`이고 `ttc_s ≤ 6 s` / `crane_boundary.distance_m ≤ 5 m` / 속도 불확실(`motion.valid = false`)이고 거리 ≤ 8 m |
| WARNING | 2 | `ttc_status = valid`이고 `ttc_s ≤ 3 s` / `crane_boundary.distance_m ≤ 2 m` |
| FAULT | 3 | 판단 불가(A-3). **수신 시스템과 협의 전 개발용 정의** |

- 거리는 항상 `crane_boundary.distance_m`(객체 박스의 가장 가까운 점 ↔ 크레인 앞면, 부호 있음)이다. 센서 거리 `distance_m`은 쓰지 않는다.
- TTC는 `ttc_status = valid`일 때만 쓴다. `ttc_range_s`(속도 불확실 범위)는 객체 결과에 **진단용으로 그대로** 넣고, 하한값은 단계 판단에 쓰지 않는다.
- 시스템 단계 = 객체 단계의 최댓값. 대표 객체(`dominant`) = 단계 높은 순 → TTC 짧은 순(null은 뒤) → 크레인 경계 거리 짧은 순 → track_id. 전체 객체 결과는 `objects`에 들어간다.

### A-2. 임계값·시간 파라미터

| 파라미터 (`risk.` 접두) | 값 | 의미 |
|---|---|---|
| `t_warn_s` / `t_caution_s` | 3.0 / 6.0 | TTC 임계값. `t_caution_s`는 object 노드 `ttc.max_ttc_s`(10 s, 넘으면 `beyond_range`) 이하여야 한다 |
| `d_warn_m` / `d_caution_m` | 2.0 / 5.0 | 크레인 경계 거리 임계값 |
| `d_unknown_m` | 8.0 | 속도 불확실 객체의 CAUTION 거리 |
| `raise_frames_warning` / `raise_frames_caution` | 1 / 2 | 상향에 필요한 연속 프레임(1 = 즉시) |
| `clear_hold_s` | 2.0 | 하향 전 낮은 조건 유지 시간(센서 stamp) |
| `clear_margin_ttc_s` / `clear_margin_d_m` | 1.0 / 1.0 | 하향 판단 시 임계값에 더하는 여유 |
| `max_predicted_age_s` | 0.5 | 단계 유지에 쓰는 예측 트랙의 최대 `since_update_s` |
| `stale_input_s` | 0.5 | 입력 중단 판정(벽시계) |
| `max_gap_s` | 2.0 | stamp 간격이 크거나 역행하면 상태 초기화(bag 재시작) |
| `world_frame` | `world` | 이 좌표계가 아니면 FAULT |

노드 파라미터: `input_topic`, `state_topic`, `level_topic`, `marker_topic`, `publish_markers`(true), `use_fusion`(true), `fusion_topic`, `fault_period_s`(0.5), `fusion.cache_frames`(100), `fusion.label_max_age_s`(2.0).

### A-3. 예외 처리

| 상황 | 처리 |
|---|---|
| `velocity_unknown` | 거리 규칙 + 속도 불확실 규칙(≤ 8 m → CAUTION) |
| `inside_boundary` / `within_margin` | 거리 ≤ 0 / ≤ 안전 여유 → 거리 규칙으로 WARNING |
| `not_approaching` / `beyond_range` | TTC 없음(null 유지), 거리 규칙만 |
| `excluded` | 판단 제외(`level: null`, `excluded: true`), 대표 객체가 되지 않음 |
| `track_id = null` | 거리 규칙만(TTC가 있어도 무시) |
| `gravity_aligned = false`, `reference_frame ≠ world`, 객체 `not_world_frame` (TF 없음) | FAULT `not_world_frame` |
| `motion`/`crane_boundary` 필드 없음 | FAULT `missing_motion_fields` |
| 알 수 없는 `ttc_status`, 거리 null, TTC 비정상 | FAULT `unknown_ttc_status` / `missing_distance` / `invalid_ttc` |
| JSON 파싱 실패 / 판단 중 예외 | FAULT `bad_input` / `assess_error` (발행은 계속) |
| 입력 없음 (벽시계 0.5 s) | FAULT `no_input`(첫 입력 전) / `stale_input`, 0.5 s마다 재발행 |
| `predicted_tracks` | `since_update_s ≤ 0.5 s`인 트랙만 하향 판단에 포함 → **유지에만** 사용, 상향에는 사용 안 함 |

FAULT는 히스테리시스 상태를 바꾸지 않는다. 직전 단계는 `hysteresis.held_level`로 함께 나간다.

### A-4. 히스테리시스

- **상향**: WARNING은 조건 1프레임에 즉시, CAUTION은 2프레임 연속(`raise_frames_*`로 변경 가능).
- **하향**: 임계값에 여유(TTC +1 s, 거리 +1 m)를 더한 조건으로 계산한 단계가 현재보다 낮은 상태가 2 s 이어져야 내린다. WARNING → CAUTION → NORMAL은 단계마다 2 s.
- **시간 기준**: 히스테리시스는 `/lidar/objects`의 `stamp_ns`(센서 시간). 입력 중단 감시만 벽시계.
- **영향**: 5–6 m(TTC 6–7 s)에 정지한 객체는 한 번 CAUTION이 되면 해제되지 않는다(하향 여유 구간). CAUTION 2프레임 규칙 때문에 CAUTION 시작이 1프레임(2차 데이터셋 0.1 s) 늦다.

---

## B. ROS2 통신 인터페이스

| 항목 | 내용 |
|---|---|
| 입력 토픽 | `/lidar/objects` (std_msgs/String, lidar-objects-v1, 변경 없음) |
| 보조 입력 | `/fusion/objects` (std_msgs/String, fusion-objects-v1, 선택, 클래스 표시용) |
| 출력 토픽 | `/risk/state` (std_msgs/String, JSON `crane-risk-v1`) |
| 위험 단계 토픽 | `/risk/level` (std_msgs/UInt8) |
| 시각화 토픽 | `/risk/markers` (visualization_msgs/MarkerArray, frame `world`) |
| QoS | 모두 RELIABLE / KEEP_LAST / depth 10 (BEST_EFFORT 구독자도 수신 확인) |
| 위험 단계 값 | 0 NORMAL, 1 CAUTION, 2 WARNING, 3 FAULT |
| 발행 시점 | `/lidar/objects` 1프레임마다 state 1개(같은 `stamp_ns`) → level → markers. 입력 중단 시 FAULT를 0.5 s마다 |

### B-1. `/risk/state` 필드

| 필드 | 내용 |
|---|---|
| `schema` | `"crane-risk-v1"` |
| `stamp_ns` | 입력 `/lidar/objects`의 `stamp_ns`(FAULT stale은 마지막 입력 stamp) |
| `source` | `"lidar"` |
| `level` / `level_code` | `"NORMAL"`…`"FAULT"` / 0–3 |
| `fault` | null 또는 `{"reason", "detail"}` |
| `reasons` | 판단 사유: `ttc_le_t_warn`, `distance_le_d_warn`, `ttc_le_t_caution`, `distance_le_d_caution`, `velocity_uncertain_distance_le_d_unknown`, `hold_clear_pending`, `hold_predicted_track`, `no_condition_met`, `fault_<reason>` |
| `dominant` | 대표 객체(객체 항목과 같은 구조) 또는 null |
| `objects[]` | `id`, `track_id`, `predicted`, `level`, `reasons`, `ttc_s`, `ttc_status`, `ttc_range_s`(진단용), `distance_m`(크레인 경계), `closing_speed_mps`, `motion_state`, `motion_reason`, `center_reference`, `excluded`, `fusion` |
| `predicted_tracks[]` | 위 + `since_update_s`, `used`(유지 판단에 쓰였는지) |
| `hysteresis` | `raw_level`, `clear_level`, `held_level`, `level_since_ns`, `clear_pending_since_ns`, `transition`(`raised`/`lowered`/`clear_pending`/`steady`/`fault`) |
| `counts` | `objects`, `excluded`, `caution`, `warning`, `predicted_used` |
| `thresholds` | 적용된 파라미터 전체 |
| `fusion` | `enabled`, `labeled_objects`, `last_rx_age_s`, `label_max_age_s`, `affects_level: false` (`use_fusion`일 때) |
| `timing` | `rx_wall_ns`, `assess_ms`, `pub_wall_ns` |
| `note` | `"development thresholds, not safety criteria; ..."` |

### B-2. 실제 출력 예 (2차 S09 지게차 접근, 카메라·Fusion 포함 재생에서 수신, `objects`는 일부만 표시)

```json
{
 "schema": "crane-risk-v1", "stamp_ns": 22601000000000, "source": "lidar",
 "level": "CAUTION", "level_code": 1, "fault": null,
 "reasons": ["ttc_le_t_caution"],
 "dominant": {"id": 5, "track_id": 5, "predicted": false, "level": "CAUTION",
   "reasons": ["ttc_le_t_caution"], "ttc_s": 5.88, "ttc_status": "valid",
   "distance_m": 8.872, "closing_speed_mps": 1.509, "motion_state": "moving",
   "motion_reason": null, "center_reference": [166.581, -2.946, 1.133], "excluded": false,
   "fusion": {"class": "forklift", "score": 0.937, "source": "fused", "flags": [],
     "lidar_stamp_ns": 22600900000000, "camera_stamp_ns": 22600900000000, "age_s": 0.1}},
 "objects": [
   {"id": 0, "track_id": 0, "predicted": false, "level": null, "reasons": ["excluded"],
    "ttc_s": null, "ttc_status": "excluded", "distance_m": -3.719, "closing_speed_mps": -0.001,
    "motion_state": "stationary", "motion_reason": null,
    "center_reference": [152.605, -0.315, 5.874], "excluded": true, "fusion": null}],
 "predicted_tracks": [],
 "hysteresis": {"raw_level": "CAUTION", "clear_level": "CAUTION", "held_level": "CAUTION",
   "level_since_ns": 22601000000000, "clear_pending_since_ns": null, "transition": "raised"},
 "counts": {"objects": 6, "excluded": 5, "caution": 1, "warning": 0, "predicted_used": 0},
 "thresholds": {"t_warn_s": 3.0, "t_caution_s": 6.0, "d_warn_m": 2.0, "d_caution_m": 5.0,
   "d_unknown_m": 8.0, "raise_frames_warning": 1, "raise_frames_caution": 1, "...": "..."},
 "fusion": {"enabled": true, "labeled_objects": 1, "last_rx_age_s": 0.07,
   "label_max_age_s": 2.0, "affects_level": false},
 "note": "development thresholds, not safety criteria; TTC is a first-order indicator (plane boundary, crane assumed static)"
}
```

이 예시는 `raise_frames_caution = 1`이던 이전 설정에서 받은 메시지라 `thresholds`에 1이 찍혀 있다. 필드 구성은 현재와 같고, 현재 기본값은 2다. `ttc_range_s` 필드는 이후에 추가되어 이 예시에는 없다. `fusion.age_s = 0.1`은 클래스가 같은 트랙의 직전 프레임 Fusion 결과에서 왔다는 뜻이다(위험 판단은 Fusion을 기다리지 않는다).

### B-3. `/risk/markers`

| namespace | 내용 |
|---|---|
| `risk_boundary` | 크레인 앞면 평면을 지면 위 선(±30 m)으로 표시, 시스템 단계 색 |
| `risk_level` | 앞면 위 10 m에 `"<단계> T<track> TTC <s> d <m> <클래스>"` 또는 `"FAULT (<사유>)"` |
| `risk_object`, `risk_object_label` | CAUTION·WARNING 객체와 유지에 쓰인 예측 트랙(흐리게)의 원판과 라벨 |

색: NORMAL 초록, CAUTION 노랑, WARNING 빨강, FAULT 자홍. 메시지마다 DELETEALL을 먼저 보낸다.

### B-4. Fusion 연계 (Fusion 코드 수정 없음)

- 안전 경로는 `/lidar/objects` → `risk_node`이고, **Fusion을 기다리지 않는다.** Fusion이 없어도 동작한다(45개 bag 전부 Fusion 없이 검증).
- `/fusion/objects`의 `lidar_ids`는 `/lidar/objects`의 **프레임 내 `id`**(track_id 아님)이고, `lidar_stamp_ns`는 그 프레임의 `stamp_ns`와 같은 정수다(Fusion 코드에서 확인). `risk/fusion_link.py`는 최근 100개 LiDAR 프레임의 `id → track_id`를 보관하고, `(lidar_stamp_ns, id)`로 정확히 일치하는 경우에만 클래스·점수를 track_id에 저장한다. 다음 프레임부터 최대 2 s 동안 `fusion` 필드로 붙인다.
- Fusion의 `nearest_horizontal_distance_m`(센서 기준 거리)은 쓰지 않는다. **클래스는 위험 단계에 영향을 주지 않는다**(`affects_level: false`).

---

## C. 실행 방법

### C-1. 환경

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=11        # 이 환경에서 프로세스 간 통신이 확인된 도메인
cd <저장소>
```

LiDAR·위험·Fusion 노드는 시스템 `python3`, 카메라 노드는 `~/venv_camera/bin/python`으로 실행한다(Launch가 분리해서 실행).

### C-2. Launch

```bash
# LiDAR + 위험 판단, 2차 데이터셋 bag 재생, 재생이 끝나면 전체 종료
ros2 launch launch/crane_safety.launch.py \
    params_file:=config/system/dataset_20261122.yaml \
    bag_path:=<bag 디렉터리>/bag exit_on_bag_end:=true

# bag은 따로 재생 (Launch 먼저 실행 후 다른 터미널에서)
ros2 launch launch/crane_safety.launch.py params_file:=config/system/dataset_20261009.yaml
ros2 bag play <bag 디렉터리>/bag

# 임계값 변경
ros2 launch launch/crane_safety.launch.py ... risk_overrides:="t_warn_s:=2.5 raise_frames_caution:=3"
ros2 launch launch/crane_safety.launch.py ... risk_params:=<다른 risk.yaml>

# YOLO + Fusion 포함 (다른 담당자 워크트리에서 실행만)
ros2 launch launch/crane_safety.launch.py params_file:=config/system/dataset_20261009.yaml \
    enable_camera:=true enable_fusion:=true \
    fusion_dir:=$HOME/Hanhwa-Ocean-Goliath-Crane-fusion \
    camera_python:=$HOME/venv_camera/bin/python bag_delay_s:=15.0 bag_path:=<bag>/bag

# RViz2 포함
ros2 launch launch/crane_safety.launch.py ... rviz:=true \
    rviz_config:=config/rviz/crane_safety_20261009.rviz
```

| 인자 | 기본값 | 설명 |
|---|---|---|
| `params_file` | (없음 = 코드 기본값) | LiDAR 노드용 데이터셋 파라미터(크레인 앞면, 제외 영역, merge 방식) |
| `lidar_nodes` | `merge,roi,voxel,ground,object` | 실행할 LiDAR 노드(쉼표 구분, 빈 값 = 없음) |
| `enable_risk` | true | |
| `risk_params` | `config/risk.yaml` | 위험 판단 파라미터 |
| `risk_overrides` | (없음) | `이름:=값` 공백 구분 → `-p risk.<이름>:=<값>` |
| `enable_camera` / `enable_fusion` | false / false | 켜면 `fusion_dir`(카메라는 `camera_python`도) 필수 |
| `fusion_dir`, `camera_python`, `camera_model` | (없음) | 경로는 하드코딩하지 않음 |
| `bag_path`, `bag_rate`, `bag_delay_s`, `exit_on_bag_end` | (없음), 1.0, 4.0, false | Fusion 포함 시 카메라 모델 로딩 때문에 `bag_delay_s:=15.0` 권장 |
| `rviz`, `rviz_config` | false, `crane_safety_20261122.rviz` | 1차 데이터셋은 `crane_safety_20261009.rviz`(시점만 다름) |
| `monitor_out` | (없음) | 통합 모니터 보고서 경로 |
| `python`, `repo_dir`, `ros_domain_id` | `python3`, launch 위치에서 계산, 현재 값 또는 11 | |

종료: Ctrl-C 한 번으로 모든 프로세스에 SIGINT가 간다(10 s 후 SIGTERM, 다시 10 s 후 SIGKILL). 각 노드는 종료할 때 통계를 로그로 남긴다.

데이터셋별 파라미터:

| 파일 | 내용 |
|---|---|
| `config/system/dataset_20261009.yaml` | 1차: 120° 스캔 3개 병합(기본), 앞면 x = 398.884, 크레인 구조물 + 장면 고정 구조물 6곳 제외 |
| `config/system/dataset_20261122.yaml` | 2차: `scan_offsets: [0]`(360° 스캔 1개), 앞면 x = 156.0, 크레인 구조물 제외(앞면 뒤 20 m까지) |

### C-3. 토픽 확인

```bash
ros2 topic echo /risk/level
ros2 topic echo /risk/state --field data | head
ros2 topic hz /risk/state
ros2 topic info -v /risk/state           # QoS 확인
python3 tools/risk_node_check.py         # risk_node 단독 통신 점검(합성 입력, 9개 항목)
tools/run_risk_bags.sh config/system/dataset_20261122.yaml <출력 디렉터리> <데이터셋>/S0*/*/   # 재생 + 모니터 + GT 평가
```

### C-4. 오류 발생 시 확인

| 증상 | 확인 |
|---|---|
| `/risk/level`이 계속 3, `fault.reason = no_input` | `/lidar/objects`가 나오는지(`ros2 topic hz`). merge 노드는 `/rgb`와 `/point_cloud_A`가 둘 다 있어야 출력한다. `ROS_DOMAIN_ID` 확인 |
| 2차 데이터셋에서 `/lidar/objects`가 안 나옴 | `params_file:=config/system/dataset_20261122.yaml`(`scan_offsets: [0]`) 사용 여부 |
| `fault.reason = not_world_frame` | `/tf_static`(world → OS1_A) 수신 여부. object 노드 로그의 `No valid TF` |
| `missing_motion_fields` | object 노드의 `motion.enabled` / `tracker.enabled`가 true인지 |
| 모든 프레임 WARNING | 크레인 앞면(`crane.face_point_*`)과 제외 영역이 데이터셋과 맞는지. `objects[]`에서 `inside_boundary`·작은 `distance_m` 객체의 위치 확인 |
| Launch가 바로 종료 | `fusion_dir`/`camera_python`/`params_file`/`bag_path` 경로 오류 메시지 확인 |

---

## D. 검증 결과

### D-1. 추가된 파일

| 파일 | 내용 |
|---|---|
| `risk/risk_assessor.py` | ROS 독립 위험 판단(객체·시스템 단계, 대표 객체, FAULT, 히스테리시스, `InputWatchdog`) |
| `risk/risk_node.py` | ROS2 노드(`/risk/state`, `/risk/level`, `/risk/markers`, 입력 감시) |
| `risk/risk_markers.py` | RViz2 마커 생성 |
| `risk/fusion_link.py` | Fusion 클래스 → track_id 연결 |
| `config/risk.yaml` | 위험 판단 파라미터(개발용 임시값) |
| `config/system/dataset_20261009.yaml`, `dataset_20261122.yaml` | 데이터셋별 LiDAR 파라미터 |
| `config/rviz/crane_safety_20261009.rviz`, `crane_safety_20261122.rviz` | 기존 RViz 설정 + `/risk/markers`, `/fusion/markers` |
| `launch/crane_safety.launch.py` | 전체 실행(ExecuteProcess) |
| `tools/risk_node_check.py` | ROS2 통신 점검(합성 입력) |
| `tools/risk_topic_monitor.py` | 재생 중 토픽 기록·규칙 검사 |
| `tools/eval_risk_gt.py` | 발행 단계와 GT 기반 단계 비교 |
| `tools/run_risk_bags.sh` | 여러 bag 재생 + 모니터 + 평가 |
| `tests/test_risk_assessor.py` (48), `tests/test_fusion_link.py` (7), `tests/test_risk_markers.py` (2), `tests/test_merge_scan_offsets.py` (2) | 단위 테스트 |
| `docs/report_step5_risk_integration.md`, `docs/images/risk_rviz_s09_caution.png` | 이 문서, RViz2 캡처 |

### D-2. 수정된 기존 파일

| 파일 | 변경 | 이유 |
|---|---|---|
| `lidar/lidar_merge_360.py` | `scan_offsets`(기본 `[-1, 0, 1]`), `log_skips`(기본 true) 파라미터 | 2차 데이터셋은 `/point_cloud_A` 1개가 360°(100 ms)라 기존 3스캔 규칙으로는 **한 프레임도 병합되지 않음**. 기본값에서는 동작 동일(테스트) |
| `lidar/lidar_roi_node.py` | 종료 시 `if rclpy.ok(): rclpy.shutdown()` | Launch 종료 때 `rcl_shutdown already called` 예외로 exit code 1 |

`lidar_object_node`, 추적·속도·TTC 코드, Fusion·YOLO 코드는 수정하지 않았다. Ground → Object 토픽 불일치는 Launch에서 `lidar_ground_node`에 `-p output_topic:=/lidar/points_preprocessed`를 주어 해결했다(코드 기본값 유지).

### D-3. 단위 테스트 — 성공 235 / 실패 0

`python3 -m pytest tests` (ROS 환경 source 후): 기존 176개 + 신규 59개.

| 항목 | 테스트 | 결과 |
|---|---|---|
| NORMAL / CAUTION / WARNING (TTC·거리, 경계값 포함) | `ObjectLevelTest` 12 | 성공 |
| FAULT (not_world_frame, 필드 없음, stale, FAULT 중 상태 유지), 코드 0–3 | `FaultTest` 5, `test_level_codes` | 성공 |
| 다중 객체 최고 단계, 대표 객체(TTC → 거리) | `SystemLevelTest` 5 | 성공 |
| TTC null, velocity_unknown, excluded, track_id null(TTC 무시), TTC 범위 하한 미사용 | 각 테스트 | 성공 |
| 히스테리시스: WARNING 즉시, CAUTION 2프레임·1프레임 깜빡임 무시, 2 s 하향, 여유값, 단계별 하향, 센서 stamp 기준, 초기화 | `HysteresisTest` 11 | 성공 |
| 입력 중단 (`InputWatchdog`: no_input, stale, 재발행 주기) | `InputWatchdogTest` 2 | 성공 |
| 합성 시나리오: 일반 접근(1 m/s), 급접근(4 m/s), 접근 후 정지, 접근 중 속도 미확정, 가림(예측 트랙), TTC 3 s 근처 변동, 입력 장애 | `ScenarioTest` 7 | 성공 |
| predicted_tracks: 상향 불가, 0.5 s 이내만 유지 | `PredictedTrackTest` 3 | 성공 |
| 마커(DELETEALL, 경계선, 객체 선택, FAULT 표시), Fusion 연결 7종, merge 스캔 선택 2종 | 11 | 성공 |

### D-4. ROS2 통신 테스트 (`tools/risk_node_check.py`, 실제 `risk_node` 프로세스) — 성공 9 / 실패 0

| 항목 | 결과 |
|---|---|
| 첫 입력 전 FAULT `no_input`(코드 3) | 성공 |
| `/lidar/objects` 구독, 프레임당 `/risk/state` 1개·같은 stamp | 성공 (4/4) |
| 단계 NORMAL → NORMAL → CAUTION(2번째 프레임) → WARNING | 성공 |
| `/risk/level` 값 0, 0, 1, 2 = state의 `level_code` | 성공 |
| 대표 객체 TTC·거리·track_id | 성공 |
| `/risk/markers` 발행(DELETEALL 먼저, 경계·단계·객체 namespace) | 성공 |
| QoS: BEST_EFFORT 구독자도 `/risk/level` 수신 | 성공 |
| TF 없음(`gravity_aligned=false`) → FAULT `not_world_frame`, 직전 WARNING 유지 표시 | 성공 |
| 입력 중단 → FAULT `stale_input` 반복 발행 | 성공 |

### D-5. 통합 테스트 (ROSbag 재생, Launch, 1배속)

데이터: 1차 35개 bag(`캡스톤디자인2_ROSbag_20261009`), 2차 10개 bag(`캡스톤디자인2_ROSbag_2차_20261122`, 2026-11-22 수령, 크레인 접근 시나리오 포함).

| 검증 항목 | 1차 35 bag | 2차 10 bag | 결과 |
|---|---|---|---|
| 1. LiDAR → 위험 노드 전달 (`/lidar/objects` = `/risk/state` 프레임) | 2,482 = 2,482 | 1,114 = 1,114 | 성공 (누락·중복·초과 0) |
| `/risk/level` 순서 = state 코드 | 35/35 bag | 10/10 | 성공 |
| `/risk/markers` 메시지 수 = state 수, DELETEALL 먼저 | 일치 | 일치 | 성공 |
| JSON 규칙(`check_state`) 위반 | 0 | 0 | 성공 (아래 주) |
| 2. TTC 유효 객체의 단계 | (해당 없음: 접근 없음) | S09: CAUTION 시작 지연 0.4 s, 해제 지연 3.0 s | 성공 (D-6) |
| 3. 최고 위험 객체 선택 | 대표 객체 = 최고 단계 객체(규칙 검사) | 같음 | 성공 |
| 4. 깜빡임 | 단계 변화는 히스테리시스 규칙대로(규칙 위반 0) | 같음 | 성공 |
| 5. 입력 중단 시 FAULT | 재생 종료 후 `stale_input` 190회 | 123회 | 성공 |
| 6. 정상 상황 무경보 | 접근 없는 bag 과경보 99프레임(전부 속도 불확실 8 m 규칙) | 89프레임(같은 원인) + S10 크레인 이동 166 | **부분 성공** (D-6) |
| 7. LiDAR 처리 성능 | S7 object 노드 p50 45.2 → 45.4 ms (위험 노드 없음 → 있음) | S09 5.7 → 5.3 ms | 성공 (영향 없음) |
| 8. 전체 파이프라인 누락·중복 | 위험 노드 기준 0 | 0 | 성공 |
| 위험 판단 처리시간 | bag별 p95 ≤ 1.8 ms | ≤ 0.8 ms | 성공 |
| FAULT (재생 중) | 0 | 1 (S06 시작 직후 TF 수신 전) | 정상 동작 |

- 주: 첫 실행에서 `level_below_raw` 18건이 나왔다. 모니터 규칙이 CAUTION 2프레임 상향(raw가 CAUTION이어도 1프레임째는 NORMAL)을 반영하지 못한 것이었다. 규칙을 고친 뒤 기록된 6,062개 상태를 다시 검사해 위반 0을 확인했다(노드 동작은 변경 없음).
- `/lidar/objects` 프레임 수는 merge 단계에서 정해진다(카메라 프레임과 스캔 짝). LiDAR 체인 자체의 프레임 누락은 이번에 따로 측정하지 않았다.
- 1차 데이터셋은 장면 고정 구조물 제외 영역 없이 돌리면 **2,467프레임 전부 WARNING**이었다(크레인 앞면 0.4–1.6 m 옆 정지 클러스터). 그래서 `dataset_20261009.yaml`에 제외 박스 6개를 넣었다(E-1).

### D-6. GT 비교 (`tools/eval_risk_gt.py`)

GT 기준 단계 = GT 박스의 크레인 앞면 거리 + GT 위치 중앙 차분 속도에 같은 규칙을 적용한 값(속도 불확실 규칙·히스테리시스 없음). 안전 정답이 아니라 "규칙이 이상적으로 동작했을 때"의 비교 기준이다.

| 시나리오 | GT CAUTION / WARNING 프레임 | 시작 지연 | 해제 지연 | 미경보 | 과경보 (유지 구간 / 그 외·원인) |
|---|---|---|---|---|---|
| 2차 S09 지게차 접근 1.5 m/s | 16 / 0 | CAUTION +0.4 s (raw +0.2 s) | 3.0 s | 3 | 21 / 8 (속도 불확실 8 m) |
| 2차 S04 사람 접근·이탈 1.2 m/s (정지 위치 약 7.8 m) | 0 / 0 | – | – | 0 | 0 / 65 (속도 불확실 8 m) |
| 1차 S2 거리 스윕 1·2 m (사람 정지) | 30 / 30 (각) | 0 s | 0 s | 0 | 0 / 0 |
| 1차 S2 3·4·5 m | 30 / 0 (각) | 0 s | 0 s | 0 | 0 / 0 |
| 1차 나머지 (S1, S2 6–50 m, S4, S7) | 0 / 0 | – | – | 0 | 0 / 99 (속도 불확실 8 m) |
| 2차 S01·S02 | 0 / 0 | – | – | 0 | 0 / 16 (같은 원인) |
| 2차 S03, S05–S08 | 0 / 0 | – | – | 0 | 0 / 0 |
| 2차 S10 크레인 이동 | 6 / 0 | 판단 불가 | | 0 | 0 / 166 (크레인 구조물이 고정 평면을 넘음) |

- 45개 bag에서 미경보는 S09의 3프레임뿐이다(트랙 확정·속도 유효 판정 0.2 s + CAUTION 2프레임 0.1 s 등).
- S10을 빼면 과경보 원인은 모두 **속도 불확실 + 8 m 규칙**이다. 객체가 처음 보일 때(트랙 확정 전)와 멈출 때 8 m 안에 있으면 CAUTION이 되고, 하향 여유(9 m)·2 s 유지로 이어진다. 요청된 규칙대로의 보수적 동작이며, 유지할지는 협의 사항이다.

### D-7. 실제 데이터 검증과 합성·가상 평면 검증의 구분

| 구분 | 데이터 | 결과 | 의미 |
|---|---|---|---|
| 합성 시나리오 (이번 단계) | 코드 생성 프레임 | 단계 전환 시점이 규칙과 일치 | 로직 검증만 |
| 합성 궤적 TTC (4단계) | 코드 생성 | 오차 ≤ max(10 %, 0.15 s) | 기존 결과 |
| 가상 평면 TTC (4단계) | 1차 S7 트럭 경로에 놓은 평면 | MAE 0.24 s | 실제 크레인 아님 |
| **크레인 앞면 방향 접근** (이번 단계) | 2차 S09 지게차, 유효 TTC 53프레임 | TTC MAE 0.56 s, p95 1.5 s, 최대 8.1 s(원인 미확인), 거리 MAE 0.31 m | 시뮬레이션 bag 1개, CAUTION 구간만 |
| 〃 | 2차 S04 사람, 유효 TTC 7프레임 | TTC MAE 0.50 s, 거리 MAE 0.21 m | 표본 적음 |
| 정지 객체 거리 | 1차 35 / 2차 S01–S09 | bag별 MAE 0.01–2.3 m (대형 차량 갤러리가 큼) | |

**검증하지 않은 것**: WARNING 구간(앞면 3 m 이내 접근)의 TTC, 실제 충돌 상황, 실제 크레인(실물) 데이터, 이동 크레인.

### D-8. RViz2 확인

- 방법: 가상 디스플레이(Xvfb :97, 소프트웨어 GL)에서 `rviz:=true`로 2차 S09 재생, 3 s 간격 화면 캡처 45장. 공유 장비의 실제 화면에는 창을 띄우지 않았다.
- 결과: CAUTION 구간 캡처(`docs/images/risk_rviz_s09_caution.png`)에서 노란 크레인 앞면 경계선, `CAUTION T5 d 6.2m` 텍스트, 지게차 포인트·박스가 함께 표시된다. NORMAL 구간은 초록 경계선이다. 마커 메시지 223개(state 수와 같음).
- 문제: 재생 종료 후 Launch가 SIGINT를 보낼 때 rviz2가 `corrupted size vs. prev_size`로 비정상 종료했다(exit −6). 실행 중 표시는 정상이었다. 소프트웨어 GL 환경의 종료 문제로 보이며 원인은 확인하지 않았다. 실제 화면(GPU)에서는 확인하지 않았다(**미실행**).

### D-9. YOLO·Fusion 포함 실행

- 방법: `tools/run_risk_bags.sh <dataset yaml> <out> <bag> -- enable_camera:=true enable_fusion:=true fusion_dir:=~/Hanhwa-Ocean-Goliath-Crane-fusion camera_python:=~/venv_camera/bin/python bag_delay_s:=15.0`. 카메라·Fusion 코드는 담당자 worktree(`feature/sensor-fusion-tuning`, 7c47060)를 수정 없이 실행만 했다(실행 후 `git status` 깨끗함). YOLO 모델 `yolo26s_capstone_varied_20261104_openvino_model`, imgsz 960, OpenVINO intel:gpu.
- 비교 기준: 같은 기본값(config/risk.yaml)으로 Fusion 없이 돌린 결과(1차 S7·S2, 2차 S09). 프레임별 stamp를 맞춰 비교했다.

| bag | 위험 프레임 (누락/중복) | Fusion 매칭 프레임 | 라벨 붙은 프레임 | dominant 객체 클래스 | Fusion 수신 시각 − 위험 판단 시각 (ms) | 위험 단계 (Fusion 없음과 차이) | assess p95 (ms, Fusion 있음/없음) |
|---|---|---|---|---|---|---|---|
| 1차 S7 트럭 횡단 25 m | 478 (0/0) | 478 | 475 | 없음 478 (dominant가 라벨 없는 객체) | p50 6.1 (0.1–20.9) | NORMAL 478, **차이 0** | 1.28 / – |
| 1차 S2 2 m | 60 (0/0) | 60 | 57 | `unknown` 57, 없음 3 | p50 5.0 (2.3–7.9) | WARNING 60, **차이 0** | 1.14 / 1.09 |
| 2차 S09 지게차 접근 | 191 (0/0) | 191 | 186 | `forklift` 186, 없음 5 | p50 3.3 (1.6–6.9) | NORMAL 149 / CAUTION 42, **공통 190프레임 차이 0** | 0.66 / 0.52 |

- GT 평가(`eval_risk_gt.py`)도 Fusion 유무와 관계없이 같다. S09: 미경보 3, 유지 과경보 21, 기타 과경보 8(속도 불확실 규칙), CAUTION 시작 지연 0.4 s(raw 0.2 s), 해제 지연 3.0 s, TTC MAE 0.56 s, 거리 MAE 0.31 m. S7·S2도 모든 항목이 같다.
- S09 프레임 수 차이(191 대 190)는 Fusion 때문이 아니다. Fusion 실행에서는 bag 첫 스캔(stamp 22588900000000, NORMAL)이 잡혔고, 기준 실행에서는 시작 타이밍 때문에 빠졌다. 그 영향으로 두 번째 프레임에서 dominant 객체의 track_id만 다르다(5 대 미확정, 거리 23.85 m, NORMAL).
- 위험 노드의 Fusion 연결 집계(S09): `linked` 191, `linked_objects` 187, `untracked_or_unknown_id` 1, `no_lidar_stamp` 381. Fusion 상태는 `full` 187 / `camera_only` 381 / `lidar_only` 4다. 2차 데이터셋은 카메라 30 Hz에 LiDAR 360° 스캔 10 Hz라 merge가 카메라 3프레임 중 1프레임에만 스캔을 낸다(`skip_missing_scan` 386). 나머지 Fusion 메시지는 `lidar_stamp_ns`가 없는 `camera_only`이고, 위험 노드는 이를 세기만 하고 무시한다.
- 카메라 노드(S09): 수신 576, 처리 568, 드롭 8, 추론 p50 33.3 ms / p95 38.3 ms, 전체 p50 42.3 ms.
- 결론: Fusion 라벨은 `/risk/state`의 객체 `fusion_class`와 마커 텍스트에 표시만 되고(`affects_level: false`) 위험 단계에는 영향을 주지 않는다. 3개 bag에서 확인했다. 클래스 정확도(S2 `unknown`)와 2차 데이터셋 `zone.yaml` 좌표 불일치는 Fusion 담당자 확인 사항이다(E-2).
- 측정 시점: 2026-11-23 01:39–01:43. S09는 측정이 끝난 뒤 대기 루프만 수동으로 중지했고, 측정 결과(monitor/eval/launch 로그, 모든 노드 정상 종료)는 온전했다. 따라서 다시 실행하지 않았다.

---

## E. 향후 작업 및 인수인계

### E-1. 아직 해결되지 않은 문제

1. **크레인 이동 미지원 (2차 S10)**: 크레인이 bag 동안 +x로 약 12 m(약 0.45 m/s) 이동한다. 앞면 평면과 제외 영역이 world에 고정되어 있어서 크레인 구조물이 평면 밖으로 나오며 WARNING이 119프레임 발생한다. 객체 거리 오차는 평균 7.0 m, 최대 12.2 m다. 앞면·제외 영역을 크레인(센서) 좌표계에 붙이고 크레인 속도를 상대 속도에 넣어야 한다. TTC 모듈 변경이라 이번 범위에서 하지 않았다.
2. **장면 고정 구조물**: 1차 데이터셋 크레인 앞면 옆 정지 클러스터 6곳(크레인 다리 등으로 추정)을 데이터셋 전용 제외 박스로 처리했다. 실제 현장에서는 크레인·현장 외곽 모델이나 배경 맵이 필요하다. 제외는 객체 중심 기준이라 박스 안에 들어간 사람도 제외된다.
3. **2차 데이터셋 크레인 구조물**: 앞면 뒤 10–15 m, 높이 6.5–10 m에 1차에 없던 구조물이 있어 제외 영역을 앞면 뒤 20 m까지 넓혔다. 실제 크레인 외곽 정보로 바꿔야 한다.
4. **속도 불확실 규칙 과경보**: 접근 없는 bag에서 CAUTION 과경보가 생긴다(1차 99, 2차 89프레임).
5. **하향 여유 구간 고착**: 5–6 m(TTC 6–7 s)에 정지한 객체는 CAUTION이 해제되지 않는다.
6. **WARNING 구간 TTC 미검증**: 실제 접근 데이터(S04·S09)는 CAUTION 구간에서 멈춘다.
7. **stale 판정은 벽시계 0.5 s**: 2차 데이터셋 1배속 재생은 스캔 간격이 벽시계 약 0.3 s다. `--rate 0.6` 미만으로 재생하면 `stale_input`이 섞일 수 있다.
8. **카메라 의존**: merge 노드가 `/rgb` 시각을 기준으로 동작하므로 카메라 토픽이 끊기면 LiDAR 위험 판단도 멈춘다(`stale_input` FAULT로 드러남).
9. **RViz2 종료 시 비정상 종료** (D-8).
10. **ROS2 패키지 없음**: 스크립트 실행 방식이다(`ros2 run` 불가).

### E-2. 다른 담당자와 협의할 사항

| 대상 | 내용 |
|---|---|
| 안전 기준 담당 / 지도교수 | 실제 임계값(T/D), 속도 불확실 규칙 유지 여부, 크레인 아래(`inside_boundary`) 처리, 클래스별 기준(예: 사람 더 엄격), FAULT 시 경보 장치 동작 |
| Fusion 담당자 | (1) Fusion 출력에 `track_ids` 또는 `crane_boundary`를 실어 줄지(현재 조인 방식으로도 정확함). (2) `config/fusion/zone.yaml`·`crane_mask.yaml`이 1차 데이터셋 좌표(앞면 x = 398.884)로 고정되어 2차에서 맞지 않음. (3) 2차 데이터셋은 카메라 3프레임에 LiDAR 1스캔이라 나머지 2프레임은 `camera_only`. (4) 크레인 제외 영역 정의 통일. (5) camera_only(위치 없음) 객체의 위험 처리. 위험 노드가 읽는 필드: `schema`, `lidar_stamp_ns`, `objects[].source/class/score/lidar_ids/flags`(바뀌면 `risk/fusion_link.py` 수정 필요) |
| YOLO 담당자 | 변경 사항 없음. Launch에서 `camera_python`, `camera_model`로 실행 |
| 수신 시스템 담당 | `/risk/level`(0–3)과 `/risk/state` 중 무엇을 받을지, FAULT 코드 3 확정, 늦게 접속하는 수신자를 위한 `TRANSIENT_LOCAL` 필요 여부. **FAULT를 NORMAL로 취급하면 안 됨** |

### E-3. 향후 추가 작업

1. 임계값·정책 확정 후 `config/risk.yaml` 갱신.
2. 크레인 이동 반영(앞면·제외 영역을 크레인 좌표계로, 크레인 속도 입력) → S10으로 검증.
3. 고정 구조물 처리(배경 맵 또는 크레인·현장 외곽 모델).
4. WARNING 구간 접근 데이터(앞면 2–3 m 안까지, 사람·차량, 속도·각도 다양)로 TTC와 경고 시점 검증.
5. 최종 경고 수신 시스템(경보 장치, 모니터링 화면) 연계.
6. 필요하면 ament_python 패키지화.
