#!/usr/bin/env python3
"""Make the demo video from overlay image sequences (system Python).

Each clip is a directory of overlay JPEGs named <camera_stamp_ns>.jpg (written
by fusion/fusion_overlay_node.py with save_dir, via
tools/measure_runtime.py --overlay). Frames are placed on a 15 fps timeline
by their sensor stamps (a frame is repeated to fill gaps such as dropped
camera frames), so the video plays at sensor real time. Each clip starts with
a title card (Korean text via PIL / Noto Sans CJK).

Usage:
    python3 tools/make_demo_video.py OUT.mp4 \
        --clip DIR "제목" ["부제"] [--clip ...] [--fps 15]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
LEGEND = [
    ("초록: 카메라+LiDAR 퓨전 (클래스 | 크레인 전면에서 가장 가까운 점까지 거리)",
     (60, 220, 60)),
    ("노랑: 카메라만 (LiDAR 점 없음, 거리 없음)", (255, 220, 0)),
    ("주황: LiDAR만 (UNKNOWN, 구역 안)", (255, 140, 0)),
]


def title_card(size, title, subtitle):
    w, h = size
    img = Image.new("RGB", (w, h), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    big = ImageFont.truetype(FONT, 40)
    small = ImageFont.truetype(FONT, 22)
    draw.text((40, h // 2 - 120), title, font=big, fill=(255, 255, 255))
    if subtitle:
        draw.text((40, h // 2 - 60), subtitle, font=small, fill=(200, 200, 200))
    y = h // 2 + 10
    for text, color in LEGEND:
        draw.text((40, y), text, font=small, fill=color)
        y += 34
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def open_writer(path, fps, size):
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec),
                                 fps, size)
        if writer.isOpened():
            return writer, codec
    raise RuntimeError("no usable video codec")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--clip", nargs="+", action="append", required=True,
                    metavar="DIR TITLE [SUBTITLE]")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--title-seconds", type=float, default=3.0)
    args = ap.parse_args()

    clips = []
    for spec in args.clip:
        frames = sorted(Path(spec[0]).glob("*.jpg"), key=lambda p: int(p.stem))
        if not frames:
            raise SystemExit(f"no frames in {spec[0]}")
        clips.append((frames, spec[1], spec[2] if len(spec) > 2 else ""))
    first = cv2.imread(str(clips[0][0][0]))
    size = (first.shape[1], first.shape[0])
    writer, codec = open_writer(args.out, args.fps, size)
    period_ns = 1e9 / args.fps
    total = 0
    for frames, title, subtitle in clips:
        card = title_card(size, title, subtitle)
        for _ in range(int(args.title_seconds * args.fps)):
            writer.write(card)
            total += 1
        stamps = [int(p.stem) for p in frames]
        for k, path in enumerate(frames):
            img = cv2.imread(str(path))
            if img.shape[1::-1] != size:
                img = cv2.resize(img, size)
            gap = (stamps[k + 1] - stamps[k]) if k + 1 < len(stamps) \
                else period_ns
            for _ in range(max(1, round(gap / period_ns))):
                writer.write(img)
                total += 1
    writer.release()
    print(f"{args.out}: {total} frames, {total / args.fps:.1f} s, codec {codec}")


if __name__ == "__main__":
    main()
