#!/usr/bin/env python3
"""Ground-removal check images (system Python, bags read only).

Applies the team preprocessing unchanged (ROI -> voxel 0.2 m -> TF-based
RANSAC ground removal, lidar/*.py defaults) to the same four frames as the
projection check, and draws:
    ground points (removed)            grey, small
    remaining points                   colour by range
    remaining points inside a GT box   red (no margin)
Labels: class and points inside the box after ground removal (before in
brackets). The legend states that the image is AFTER ground removal.

Each frame starts from a fresh GroundRemover (TF prior only, no plane carried
over from earlier frames); the RANSAC mode is printed in the legend.

Usage:
    python3 tools/check_ground.py [--out DIR]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image as PILImage, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from check_projection import DATA, Bag  # noqa: E402
from eval_objects_gt import gt_boxes, inside_box  # noqa: E402
from ground_filter import GroundRemover, prior_from_transform  # noqa: E402
from projection import EDGES, cloud_to_world  # noqa: E402
from roi_filter import filter_roi  # noqa: E402
from voxel_filter import voxel_downsample  # noqa: E402

FRAMES = [
    ("S2_거리스윕_3명/cap02_row_sweep_3p_1_50_s14_x015.0m_run01", 0),
    ("S1a_클래스갤러리_차량/cap01a_gallery_vehicles_25m_s01_yaw000_run01", 0),
    ("S7_트럭횡단/cap07_truck_crossing_25m_s00_static_run01", 224),
    ("S4_차량방향_8방향/s10_yaw_sweep_vehicles_s01_yaw045_run01", 0),
]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def legend(vis, lines):
    """Korean legend box at the bottom-left, over the empty floor (objects
    sit in the upper half; OpenCV cannot draw Hangul)."""
    image = PILImage.fromarray(vis[:, :, ::-1])
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 26)
    pad, step = 12, 34
    width = max(draw.textlength(text, font=font) for text, _ in lines)
    top = image.height - (step * len(lines) + 2 * pad)
    draw.rectangle((0, top, width + 2 * pad, image.height), fill=(0, 0, 0))
    for i, (text, color) in enumerate(lines):
        draw.text((pad, top + pad + i * step), text, font=font, fill=color)
    return np.asarray(image)[:, :, ::-1].copy()


def check(bag_path, index, out):
    bag = Bag(DATA / bag_path)
    camera, lidar_pose, poses = bag.calibration()
    recorded, gt = bag.measuring()[index]
    image = bag.image_at(recorded, gt["camera_stamp_ns"])
    raw, _ = bag.merged_scan(recorded, gt["camera_stamp_ns"])

    voxel = voxel_downsample(filter_roi(raw)[0], 0.2)
    prior = prior_from_transform(*poses["OS1_A"], 0.0)
    ground, result = GroundRemover().process(voxel, prior)
    world = cloud_to_world(voxel, lidar_pose)
    kept = ~ground

    uv, _, in_image = camera.project_points(world)
    vis = image.copy()
    for u, v in uv[ground & in_image].astype(int):
        cv2.circle(vis, (u, v), 1, (150, 150, 150), -1)

    rng = np.linalg.norm(voxel, axis=1)
    colors = cv2.applyColorMap(
        np.clip(rng / 60.0 * 255, 0, 255).astype(np.uint8).reshape(-1, 1),
        cv2.COLORMAP_TURBO).reshape(-1, 3)
    in_any_box = np.zeros(len(world), dtype=bool)
    objects = []
    for object_id, cls, corners in gt_boxes(gt, bag.scene):
        inside = inside_box(world, corners, margin=0.0)
        in_any_box |= inside & kept
        objects.append({"object_id": object_id, "class": cls,
                        "before": int(inside.sum()),
                        "after": int((inside & kept).sum())})
        cuv, front = camera.project(corners)
        for a, b in EDGES:
            if front[a] and front[b]:
                cv2.line(vis, tuple(cuv[a].astype(int)),
                         tuple(cuv[b].astype(int)), (0, 255, 0), 2,
                         cv2.LINE_AA)
        box = camera.box2d(corners)
        if box:
            u0, v0 = int(box["box"][0]), int(box["box"][1])
            cv2.putText(vis, f"{cls} n={objects[-1]['after']} "
                        f"({objects[-1]['before']})",
                        (u0, max(v0 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2, cv2.LINE_AA)

    rest = kept & ~in_any_box & in_image
    for (u, v), c in zip(uv[rest].astype(int), colors[rest]):
        cv2.circle(vis, (u, v), 2, tuple(int(x) for x in c), -1)
    for u, v in uv[in_any_box & in_image].astype(int):
        cv2.circle(vis, (u, v), 3, (0, 0, 255), -1)

    vis = legend(vis, [
        (f"지면 제거 후 (팀 RANSAC, mode={result.mode}, "
         f"지면 {int(ground.sum())} / 전체 {len(voxel)}점)", (255, 255, 0)),
        ("회색 작은 점: 지면으로 제거된 점", (200, 200, 200)),
        ("거리색 점: 남은 점 (파랑 가까움 → 빨강 약 60 m)", (120, 220, 255)),
        ("빨강: GT 박스 안의 남은 점 (여유 0 m)", (255, 80, 80)),
        ("라벨: 클래스 n=제거 후 박스 안 점 (제거 전)", (255, 255, 0)),
    ])
    name = f"{bag.dir.name}_m{index:03d}_ground.jpg"
    cv2.imwrite(str(out / name), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
    record = {"image": str(out / name), "bag": bag.dir.name,
              "measuring_index": index, "mode": result.mode,
              "voxel_points": len(voxel), "ground_points": int(ground.sum()),
              "plane_normal": None if result.normal is None
              else np.round(result.normal, 4).tolist(),
              "plane_height": result.height, "objects": objects}
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path.home() / "fusion_work" / "results"
                                         / "proj_check" / "ground_check"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = [check(path, index, out) for path, index in FRAMES]
    with open(out / "summary.json", "w", encoding="utf8") as handle:
        json.dump(records, handle, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
