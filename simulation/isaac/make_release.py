"""Lay out the re-recorded bags exactly like the 2026-10-09 release: scenario folders with bag/ + gt.json, bags.csv,
camera videos with green ground-truth boxes (960x540, 15 fps) and a README describing what differs.

  python make_release.py [--out release] [--no-video]

bag_0.db3 files are hard-linked from out/<bag>_isaac, so the release takes almost no extra disk space.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rosbag_io as rb  # noqa: E402
import scene_lib as sl  # noqa: E402

GROUPS = [("cap01a", "S1a_클래스갤러리_차량", "1_S1a_클래스갤러리_차량"), ("cap01b", "S1b_클래스갤러리_소품", "2_S1b_클래스갤러리_소품"),
          ("cap02", "S2_거리스윕_3명", "3_S2_거리스윕_3명"), ("s10_", "S4_차량방향_8방향", "4_S4_차량방향_8방향"), ("cap07", "S7_트럭횡단", "5_S7_트럭횡단")]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
GREEN = (0, 220, 0)
README = """# 재현 데이터 설명

Isaac Sim 4.2 실사 장면으로 다시 녹화한 ROS 2 Humble bag입니다. 폴더 구조, 토픽, 메시지 형식, 정답(GT) 형식은 원본 릴리스(2026-10-09)와 같습니다.

## 폴더
- `<시나리오>/<bag 이름>/bag/`: rosbag2(sqlite3)
- `<시나리오>/<bag 이름>/gt.json`: 그 bag의 정답(= `/eval/scene_info`)
- `<시나리오>/bags.csv`: bag별 카메라 프레임 수와 LiDAR 메시지 수
- `참고용_카메라_동영상(mp4)/`: 카메라 영상(960×540, 15 fps). 초록 박스는 정답 박스입니다.

## 원본과 다른 점
1. 정답 박스는 원본 값을 그대로 씁니다. 자전거만 실물 크기로 줄였기 때문에, 자전거 박스(3.0×1.0×2.8 m)는 실제 자전거보다 큽니다.
2. 승용차는 NVIDIA `generic_suv_compact_2019` 에셋을 박스에 맞게 줄인 것입니다. 트럭·굴착기·텔레핸들러·시저리프트·자전거·받침 블록은 NVIDIA 서버에 없어 직접 모델링했습니다.
3. LiDAR 메시지는 빠짐없이 녹화됩니다(30 Hz). 원본은 렌더 지연으로 일부가 빠져 있습니다.
4. bag의 시각은 시뮬레이션 시간입니다. 원본 bag은 수신 시각이 실제 시계 기준입니다.

주의 사항(카메라 축, LiDAR 120° 섹터, `--clock`, `use_sim_time`)은 원본 README와 같습니다.
"""


def project(P, K, R, T):
    pc = (np.asarray(P, float) - T) @ R
    Z = -pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * pc[:, 0] / Z + K[0, 2]
        v = -K[1, 1] * pc[:, 1] / Z + K[1, 2]
    return np.stack([u, v], 1), Z


def draw(img, gt, boxes, cam):
    """Banner + green boxes in the style of the original reference videos (input 1920x1080, output 960x540)."""
    K, R, T = cam
    im = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
    for o in gt["objects"]:
        corners = o.get("box_corners_world") or boxes.get(o["object_id"])
        if corners is None:
            continue
        uv, Z = project(corners, K, R, T)
        if (Z <= 0.3).any():
            continue
        p = (uv * 0.5).astype(int)
        for a, b in EDGES:
            cv2.line(im, tuple(p[a]), tuple(p[b]), GREEN, 1, cv2.LINE_AA)
        top = p[np.argmin(p[:, 1])]
        cv2.putText(im, o.get("label", ""), (int(top[0]) - 12, int(top[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, GREEN, 1, cv2.LINE_AA)
    idx = gt.get("measurement_frame_index", -1)
    title = f"{gt['bag_name']}  {gt['measurement_state']} {idx if idx >= 0 else ''}  t={gt['camera_stamp_ns'] * 1e-9:.3f}"
    cv2.rectangle(im, (0, 0), (960, 22), (0, 0, 0), -1)
    cv2.putText(im, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "release"))
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    bags = sorted(os.path.basename(p)[:-len("_isaac")] for p in glob.glob(os.path.join(HERE, "out", "*_isaac")) if os.path.isdir(p))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "README.md"), "w", encoding="utf-8") as f:
        f.write(README)
    vid_dir = os.path.join(a.out, "참고용_카메라_동영상(mp4)")
    os.makedirs(vid_dir, exist_ok=True)
    for prefix, folder, vid_name in GROUPS:
        group = [b for b in bags if b.startswith(prefix)]
        if not group:
            continue
        gdir = os.path.join(a.out, folder)
        rows, writer = [], None
        for bag in group:
            src = os.path.join(HERE, "out", bag + "_isaac")
            dst = os.path.join(gdir, bag, "bag")
            os.makedirs(dst, exist_ok=True)
            for name in ("bag_0.db3", "metadata.yaml"):
                d = os.path.join(dst, name)
                if os.path.exists(d):
                    os.remove(d)
                try:
                    os.link(os.path.join(src, name), d)
                except OSError:
                    shutil.copy2(os.path.join(src, name), d)
            r = rb.BagReader(src)
            info = json.loads(rb.read_string(r.first("/eval/scene_info")))
            with open(os.path.join(gdir, bag, "gt.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=1)
            count = {t: r.c.execute("select count(*) from messages where topic_id=?", (r.topics[t][0],)).fetchone()[0] for t in ("/rgb", "/point_cloud_A")}
            rows.append((bag, count["/rgb"], count["/point_cloud_A"]))
            if not a.no_video:
                scene = sl.load_scene(os.path.join(HERE, "scenes", bag + ".json"))
                C = scene["rig"]["camera"]
                cam = (np.array(C["K"]).reshape(3, 3), sl.quat_to_mat(C["q_xyzw"]), np.array(C["t"]))
                boxes = {g["object_id"]: g["box_corners_world"] for g in info["ground_truth"]}
                gts = {}
                for _, b in r.messages("/eval/ground_truth"):
                    g = json.loads(rb.read_string(b))
                    gts[g["camera_stamp_ns"]] = g
                if writer is None:
                    writer = cv2.VideoWriter(os.path.join(vid_dir, vid_name + ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (960, 540))
                q = "select data from messages where topic_id=? order by timestamp"
                for (data,) in r.c.execute(q, (r.topics["/rgb"][0],)):
                    m = rb.read_image(bytes(data))
                    g = gts.get(int(round(m["t"] * 1e9))) or gts[min(gts, key=lambda t: abs(t - m["t"] * 1e9))]
                    rgb = np.frombuffer(m["data"], np.uint8).reshape(m["h"], m["w"], 3)
                    writer.write(draw(rgb[..., ::-1], g, boxes, cam))
            print("released", bag, flush=True)
        with open(os.path.join(gdir, "bags.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["bag_name", "camera_frames", "lidar_messages"])
            w.writerows(rows)
        if writer is not None:
            writer.release()
    print("RELEASE_DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
