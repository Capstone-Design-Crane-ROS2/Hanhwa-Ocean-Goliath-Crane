# 11단계. 실측 ROSbag(2026-11-19) LiDAR·위험 판단 ROS2 통합 검증

> **요약**
> - 실측 9개 bag(3,830스캔)을 기존 ROS2 시스템(LiDAR 체인 → risk_node → `/risk/*`)으로 처리했습니다. LiDAR 알고리즘(클러스터링·추적·속도 유효성)과 기본 파라미터는 바꾸지 않았고, 실측용 설정 파일·launch 선택 옵션·실행 스크립트만 추가했습니다.
> - 최종 재생: 9개 중 8개 bag 스캔 누락 0, 1개(S08) 시작 직후 2스캔 누락. 모든 bag에서 timestamp가 원본과 같고, world 프레임 100 %, 지면 적합 100 %, 규칙 위반 0, `/risk/level` = `/risk/state`, 로그 ERROR 0입니다.
> - 시야 밖 정지 구조물로 인한 WARNING은 없어졌습니다(S01 raw WARNING 409 → 117프레임). 남은 "중심이 영상 밖인 WARNING"은 영상 가장자리에 몸 일부가 걸친 실제 사람입니다(영상 확인).
> - `risk_node` 단독 실행 + SIGINT 종료 시 traceback을 고쳤습니다. 시뮬레이션 회귀(S10·2차 S09·1차 S7)는 기존 결과와 지표 차이 0, 단위 테스트 309개 통과입니다.
> - **가상 경계(world x = 2.0 m)는 검증용입니다. 실제 크레인이 없으므로 위험 단계는 로직 동작 확인이며 충돌 위험 정확도가 아닙니다.** GT가 없으므로 ID Switch·검출률 정답 수치는 없습니다.
>
> 작성 2026-12-01, 브랜치 `feature/lidar-dataset2-validation`(커밋 전). 결과: `docs/results/step11_real_20261119/`.

---

## 1. 구분

| 구분 | 항목 |
|---|---|
| **구현 완료** | 실측 설정 `config/system/real_20261119.yaml`(merge `camera_trigger: false`·`scan_offsets: [0]`, 전방 ROI, 가상 앞면, 카메라 시야 밖 제외 상자 21개) / launch 선택 옵션 `bag_topics`·`bag_remaps`·`static_tf`·`bag_play_args`(기본 빈 값 = 기존 실행과 같음) / `tools/run_real_bags.sh`(영상 미재생 기본) / `risk/risk_node.py` 종료 처리 |
| **재검증 완료** | 실측 9개 ROS2 재생(최종 설정), FAULT·복구·재시작 시험, 시뮬레이션 회귀 3개, 단위 테스트 309 |
| **추가 개선 필요** | 시작 직후 스캔 누락 잔여(S08 2스캔, object 노드 쪽, 담당자 협의) / 가상 경계·제외 상자는 검증용 근사(실제 크레인 외곽 필요) / 속도 null·사람 분리(다른 팀원 담당, 현상만 기록) / Fusion 실측 연계(`/lidar/merge_sync` 짝 부족, 담당자) |

## 2. 수정 파일

| 파일 | 변경 |
|---|---|
| `config/system/real_20261119.yaml` (신규) | 위 설정. world TF 유도 과정·ROI·제외 상자 근거를 주석으로 기록 |
| `launch/crane_safety.launch.py` | 옵션 4개 추가. `static_tf`는 `static_transform_publisher` 실행 파일을 직접 실행(`ros2 run` 래퍼는 종료 후 자식이 남았음) |
| `tools/run_real_bags.sh` (신규) | 실측 재생 + 체인·객체·위험 모니터. 기본 재생 토픽 `/livox/points /tf_static`(영상 제외, 4절) |
| `risk/risk_node.py` | SIGINT 처리(3절) |

바꾸지 않은 것: `lidar/*`(클러스터링·추적·속도·QoS), 1·2차 시뮬레이션 설정, `config/risk.yaml`, Fusion·YOLO, 기존 결과 파일.

world TF: README 지면 평면(`n = [0.0477, 0.3635, 0.9304]`, d = 2.684)으로 world를 정의(원점 = 센서 아래 지면, z = 지면 법선, x = 카메라 정면)하고, `livox_frame`은 bag `/tf_static`에서 이미 `camera_color_optical_frame`의 자식이므로 **world → `camera_link`**(트리 루트)로 발행합니다. 역합성 오차 1e-5.

## 3. risk_node SIGINT 오류

- 원인: rclpy 기본 시그널 핸들러가 SIGINT를 받자마자 context를 종료하고, executor가 이미 꺼낸 `/lidar/objects` 콜백이 그 뒤에 publish하면서 `publisher's context is invalid`(입력 중), `failed to initialize wait set`(대기 중) 예외가 났습니다. launch로 실행·종료할 때는 나타나지 않았습니다.
- 수정: `rclpy.init(signal_handler_options=SIGTERM)` + `signal.signal(SIGINT, default_int_handler)` → SIGINT는 KeyboardInterrupt로 받아 context가 살아 있는 상태에서 통계 출력·정리·`rclpy.shutdown()`. SIGTERM은 rclpy 핸들러 유지, 종료 후에는 `publish()`가 아무것도 하지 않고 통계는 stdout으로 출력합니다. SIGINT가 무시 상태로 시작되는 경우(스크립트의 `&` 실행)도 명시적으로 핸들러를 설치합니다.
- 검증(`fault_test_final/`): SIGINT 입력 처리 중 / SIGINT 대기 중 / SIGTERM 대기 중 → 모두 exit 0, traceback 0, context 오류 메시지 0. 수정 전에는 입력 중·대기 중 모두 exit 1 + traceback.

| 시험 단계 | 결과 |
|---|---|
| world TF 없음 | 48프레임 FAULT `not_world_frame`, 지면 passthrough |
| TF 발행 시작 | 즉시 정상 단계로 복구(지면 fit) |
| risk_node SIGINT → 2 s 후 재시작 | exit 0, 재시작 후 바로 판단 재개 |
| 이전 시각 bag(S06) 재생 | reset 1회 후 정상 |
| 입력 중단 | `stale_input` FAULT 반복, 재입력 시 해제 |
| 체인 수신 | S07+S06 266스캔 전부 수신 |

## 4. 시작 직후 스캔 누락 분석

| 관점 | 확인 결과 |
|---|---|
| 노드 준비 순서 | object 노드는 재생 8 s 전에 시작·구독 완료. 재생 지연 4 → 8 s로 늘려도 누락이 그대로 → 준비 순서 문제가 아님 |
| 구독 초기화 | ground 노드는 모든 스캔을 발행(모니터 수신 포함). 누락은 ground → object 사이에서만, 항상 재생 시작 후 0.7 s 이내(인덱스 0–7) |
| bag 플레이어 | **영상 포함 재생 시 처음 1.1 s 분량(11–14스캔)이 20–70 ms 안에 몰려 발행**(원본 간격 100 ms). 플레이어가 대용량 영상(1280×720 rgb8)을 읽느라 늦어진 만큼 따라잡는 현상. 영상 제외 시 몰림이 3스캔으로 줄고, 읽기 버퍼를 키우면 20스캔으로 악화 |
| QoS | voxel·ground·object 구독이 RELIABLE + KEEP_LAST **depth 5**. object 노드는 프레임당 약 12 ms라 몰린 스캔이 쌓이고, 5개를 넘으면 오래된 스캔이 덮어써짐(S05 진단: 11스캔 몰림에서 지연 9 → 55 ms까지 누적) |

- 조치(내 범위): 실측 스크립트 기본 재생에서 영상 제외(LiDAR·위험 판단은 영상을 쓰지 않음; `camera_trigger: false`이면 영상은 `/lidar/merge_sync`에만 쓰임). 마지막 스캔 누락은 `--wait-for-all-acked 2000`으로 해결.
- 결과: 누락 bag 7/9 → 1/9(S08 인덱스 1·2). S08은 영상 없이도 첫 3스캔이 함께 도착했고 object 노드 첫 지연이 138 ms(평소 p95 34 ms)였습니다. 첫 콜백 준비 시간 + 3스캔 몰림이 겹친 것으로 추정하지만 확정하지 못했습니다.
- 남은 제안(LiDAR 담당과 협의, 이번에 수정하지 않음): 체인 구독 depth를 10 이상으로, 또는 object 노드 첫 프레임 준비(warm-up). 시뮬레이션 bag(영상 포함)도 같은 구조라 S7에서 1프레임 누락이 관찰된 적이 있습니다.

## 5. 다듬은 제외 영역 재생 비교 (1차 실행 → 최종)

1차 = 넓은 제외 상자 + 영상 재생(11-30), 최종 = 계단형 21개 상자 + 영상 미재생. raw WARNING = 히스테리시스 전 판정. "시야 밖만" = WARNING 판정 객체가 모두 영상 밖에 투영되는 프레임.

| bag | 처리 프레임 | 발행 단계 | raw WARNING | 시야 밖만 |
|---|---|---|---|---|
| S01 | 409 → 411 | W 409 → N 1 / C 208 / W 202 | 409 → 117 | 341 → 49 |
| S02 | 309 → 310 | W 309 → W 310 | 309 → 310 | 0 → 0 |
| S03 | 179 → 180 | W 179 → W 180 | 45 → 41 | 18 → 14 |
| S04 | 829 → 830 | W 829 → W 830 | 829 → 824 | 143 → 137 |
| S05 | 456 → 460 | W 86 / C 370 → W 90 / C 370 | 35 → 33 | 32 → 30 |
| S06 | 150 → 150 | N 22 / C 128 → N 29 / C 121 | 0 → 0 | 0 → 0 |
| S07 | 116 → 116 | 같음 (N 1 / C 88 / W 27) | 16 → 16 | 0 → 0 |
| S08 | 848 → 848 | W 447 / C 165 / N 236 → W 213 / C 49 / N 586 | 122 → 84 | 73 → 35 |
| S09 | 521 → 523 | C 428 / W 92 → C 427 / W 95 | 34 → 28 | 22 → 18 |

- 남은 "시야 밖만" WARNING의 정체(영상 확인, `docs/results/step11_real_20261119/real_run3_final/ov_edge_warn.jpg`): S04·S05 (3.9, 3.1) = 영상 왼쪽 끝 사람, S01 (2.9, 2.3) = 왼쪽 끝 사람, S09 (2.0, −2.0) = 오른쪽 끝 사람. 중심만 영상 밖이고 몸 일부가 보이는 실제 사람이므로 잘못된 경보가 아닙니다. 시야 경계(기울기 0.708)와 상자(0.8) 사이 여유 구간에 있습니다. S03 (1, −1, 2.2 m 높이) 5프레임은 정체 미확인입니다.
- S02·S04가 전 프레임 WARNING인 것은 사람이 센서 앞 3–4 m(가상 앞면에서 2 m 이내)에 계속 있기 때문이고 규칙대로입니다. 단계 분포는 가상 경계 위치에 좌우됩니다.

## 6. 실측 시나리오별 결과 (최종 재생)

공통: 같은 프레임 Track ID 중복 0, 재생 중 FAULT 0(시작 전 `no_input`, 종료 후 `stale_input`만), 마커 메시지 수 = 상태 메시지 수, 위험 판단 p95 1.2–1.7 ms.

| bag | 스캔 처리 | 시야 내 트랙 / 최장 | 화면 안쪽 생성·종료 | 1 m 초과 중심 점프 | 시야 내 사람 속도 null | 유효 TTC 객체 |
|---|---|---|---|---|---|---|
| S01 정지 | 411/411 | 20 / 380 | 3 / 2 | 4 | 40 % | 60 |
| S02 보행 | 310/310 | 33 / 305 | 2 / 3 | 10 | 30 % | 40 |
| S03 쪼그려 앉기 | 180/180 | 12 / 178 | 2 / 0 | 3 | 17 % | 2 |
| S04 교차·가림 | 830/830 | 29 / 657 | **10 / 10** | 15 | 40 % | 242 |
| S05 일렬 | 460/460 | 22 / 352 | 8 / 7 | 6 | 50 % | 1 |
| S06 이탈 | 150/150 | 14 / 90 | 3 / 1 | 3 | 60 % | 0 |
| S07 모임 | 116/116 | 18 / 83 | 3 / 3 | 0 | 51 % | 2 |
| S08 빈 운동장 | 848/850 | 12 / 243 | 0 / 1 | 5 | 96 % (먼 카트 등 정지물) | 43 |
| S09 근접 2명 | 523/523 | 10 / 229 | 1 / 2 | 2 | 67 % | 9 |

- 화면 안쪽 생성·종료와 중심 점프는 ID 끊김 **후보**입니다(정답 없음). 영상으로 본 사례: S01 k256→279 붙어 있던 두 사람 분리 시 한 명은 새 ID, S09 k174 나란히 걷는 두 사람이 한 객체(오프라인 분석, 같은 함수).
- 속도 null·사람 병합은 다른 팀원 담당으로 현상만 기록했습니다.

## 7. 시뮬레이션 회귀

| bag | 결과 |
|---|---|
| 2차 S10 (tf 모드) | `S10_tf.eval.json`과 비시간 지표 914개 차이 0 |
| 2차 S09 | `S09_tf.eval.json`과 718개 차이 0 |
| 1차 S7 | 첫 재생은 재생 단계 손실(merge 입력 1,211 → 1,142, NUC 부하 평균 약 4)로 419프레임. 재실행에서 `S7_static.eval.json`과 1,826개 차이 0 |
| 단위 테스트 | 309 통과 |

## 8. 재현

```bash
source /opt/ros/humble/setup.bash; export ROS_DOMAIN_ID=11
D=~/capstone_data/캡스톤디자인2_ROSbag_실측_20261119
tools/run_real_bags.sh <out> $D/S0*/*/          # 약 11분, 영상 미재생
REAL_TOPICS="/livox/points /tf_static /camera/camera/color/image_raw" \
  tools/run_real_bags.sh <out> $D/S07_*/*/      # 영상 포함(Fusion용), 시작 몰림 주의
python3 -m pytest tests                          # 309
```
