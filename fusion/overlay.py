"""Draw fusion results on a camera image (OpenCV + NumPy, no ROS).

Shared by fusion_overlay_node.py (live) and tools/render_overlay.py
(offline video). Input objects are fusion-objects-v1 dicts.

    fused        green box (YOLO box), "class score | front X.X m"
    camera_only  yellow box, "class score | no LiDAR"
    lidar_only   orange box (projected 3D extent of the points),
                 "UNKNOWN | front X.X m"; listed in the side panel when out
                 of the camera view
    held         (object dict with "held": true, demo overlay only, see
                 fusion/overlay_hold.py) the object's box drawn dimmed with
                 a thin line and "(held)" after the label
clean=True (demo screen): no header lines, no scores, no "(held)" or
"no LiDAR" tags, no out-of-view list; a short Korean label per box
("사람 4.2 m", camera-only "사람", LiDAR-only "물체 4.2 m"), drawn with PIL.
draw_notice() writes a Korean notice ("준비 중") in the middle of an image.
"front" = the object's front_distance_m from the fusion node: outward
distance of its nearest point from the crane front plane of that frame
(fusion/crane_site.py, not GT).
"""

import cv2
import numpy as np

COLORS = {
    "fused": (60, 220, 60),
    "camera_only": (0, 220, 255),
    "lidar_only": (0, 140, 255),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX
HELD_DIM = 0.55          # color factor of held boxes


def front_distance(obj):
    return obj.get("front_distance_m")


def _box_corners(center, size):
    c, h = np.asarray(center, float), np.asarray(size, float) / 2.0
    signs = np.array([[sx, sy, sz] for sz in (-1, 1)
                      for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return c + signs * h


def _label(img, text, x, y, color, scale, placed=None):
    """Text on a black box; with `placed`, moved up (then below) until it
    does not overlap earlier labels."""
    (w, h), base = cv2.getTextSize(text, FONT, scale, 2)
    y = max(int(y), h + 4)
    if placed is not None:
        def hit(yy):
            r = (int(x), yy - h - 4, int(x) + w + 4, yy + base - 2)
            return any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3]
                       and q[1] < r[3] for q in placed)
        step = h + base + 2
        start = y
        while hit(y) and y - step >= h + 4:
            y -= step
        if hit(y):
            y = start
            while hit(y) and y + step < img.shape[0]:
                y += step
        placed.append((int(x), y - h - 4, int(x) + w + 4, y + base - 2))
    cv2.rectangle(img, (int(x), y - h - 4), (int(x) + w + 4, y + base - 2),
                  (0, 0, 0), -1)
    cv2.putText(img, text, (int(x) + 2, y - 2), FONT, scale, color, 2,
                cv2.LINE_AA)


def _clean_text(obj):
    from risk_band import CLASS_KO
    src = obj["source"]
    name = "물체" if src == "lidar_only" else \
        CLASS_KO.get(obj.get("class"), obj.get("class") or "물체")
    dist = front_distance(obj)
    if src != "camera_only" and dist is not None:
        return f"{name} {dist:.1f} m"
    return name


def _clean_labels(img, labels):
    """Korean labels (text, x, y_top_of_box, bgr) on dark tags, in place.
    Falls back to OpenCV (English class names) without PIL or the font."""
    from risk_band import Image, ImageDraw, _font
    if not labels:
        return img
    h = img.shape[0]
    font = _font(max(14, h // 30)) if Image is not None else None
    if font is None:
        for text, x, y, color in labels:
            _label(img, text.encode("ascii", "ignore").decode() or "obj",
                   x, y - 2, color, 0.5)
        return img
    pil = Image.fromarray(np.ascontiguousarray(img[:, :, ::-1]))
    draw = ImageDraw.Draw(pil, "RGBA")
    placed = []
    pad = max(3, h // 160)
    for text, x, y, color in labels:
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        x0 = int(max(0, min(x, img.shape[1] - tw - 2 * pad)))
        y0 = int(y) - th - 2 * pad - 2
        if y0 < 0:
            y0 = int(y) + 2
        rect = [x0, y0, x0 + tw + 2 * pad, y0 + th + 2 * pad]
        for q in placed:   # move up past earlier tags
            if rect[0] < q[2] and q[0] < rect[2] and rect[1] < q[3] \
                    and q[1] < rect[3]:
                shift = rect[3] - q[1] + 2
                rect[1] -= shift
                rect[3] -= shift
        if rect[1] < 0:   # pushed off the top: keep it inside the image
            rect[3] -= rect[1]
            rect[1] = 0
        placed.append(rect)
        rgb = (color[2], color[1], color[0])
        draw.rectangle(rect, fill=(0, 0, 0, 190))
        draw.rectangle([rect[0], rect[1], rect[0] + 3, rect[3]],
                       fill=rgb + (255,))
        draw.text((rect[0] + pad + 3 - tb[0], rect[1] + pad - tb[1]), text,
                  font=font, fill=(255, 255, 255, 255))
    img[:] = np.asarray(pil)[:, :, ::-1]
    return img


def draw_frame(image_bgr, objects, camera=None, header=None, scale=1.0,
               clean=False):
    """Return a copy of image_bgr with the objects drawn.

    Args:
        image_bgr: (H, W, 3) uint8 at the camera resolution.
        objects: fusion-objects-v1 object dicts.
        camera: projection.Camera at the image stamp, needed to draw
            lidar_only objects. Labels show front_distance_m.
        header: optional list of text lines for the top-left banner.
        scale: output scale (e.g. 0.5 for 960x540); drawing happens after
            resizing so lines stay readable.
    """
    img = cv2.resize(image_bgr, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_AREA) if scale != 1.0 \
        else image_bgr.copy()
    fs = 0.5 if scale < 0.75 else 0.7
    line = int(26 * (fs / 0.5))
    side = []
    placed = []
    clean_labels = []
    # Banner first, so object labels are stacked around it.
    y = 8
    for text in ([] if clean else list(header or [])):
        _label(img, text, 8, y + 22 * (fs / 0.5), (255, 255, 255), fs, placed)
        y += line
    for obj in objects:
        src = obj["source"]
        color = COLORS.get(src, (255, 255, 255))
        held = bool(obj.get("held"))
        if held:
            color = tuple(int(c * HELD_DIM) for c in color)
        dist = front_distance(obj)
        dist_txt = f"front {dist:.1f} m" if dist is not None else ""
        if src == "lidar_only":
            text = f"UNKNOWN | {dist_txt}"
            box = None
            if camera is not None and obj.get("center_raw_world") is not None:
                uv, _, inside = camera.project_points(_box_corners(
                    obj["center_raw_world"], obj["size_observed_m"]))
                if inside.any():
                    uv = uv[~np.isnan(uv).any(axis=1)]
                    box = (*uv.min(axis=0), *uv.max(axis=0))
            if box is None:
                if not clean:
                    side.append((text, color))
                continue
        else:
            box = obj["box_xyxy"]
            score = obj.get("score")
            text = f"{obj['class']} {score:.2f}" if score is not None \
                else obj["class"]
            text += f" | {dist_txt}" if src == "fused" else " | no LiDAR"
        if held:
            text += " (held)"
        u0, v0, u1, v1 = (np.asarray(box, float) * scale).tolist()
        cv2.rectangle(img, (int(u0), int(v0)), (int(u1), int(v1)), color,
                      1 if held else 2)
        if clean:
            clean_labels.append((_clean_text(obj), u0, v0, color))
        else:
            _label(img, text, u0, v0 - 2, color, fs, placed)
    if clean:
        return _clean_labels(img, clean_labels)

    if side:
        _label(img, "out of view:", 8, y + 22 * (fs / 0.5), (200, 200, 200),
               fs, placed)
        y += line
        for text, color in side:
            _label(img, text, 8, y + 22 * (fs / 0.5), color, fs, placed)
            y += line
    return img


def draw_notice(img, text, small=""):
    """Korean notice in the middle of img (BGR, in place): dark box, white
    text (Noto Sans CJK via fusion/risk_band.py), optional second line.
    Falls back to OpenCV text (no Hangul) when PIL or the font is missing."""
    from risk_band import Image, ImageDraw, _font
    h, w = img.shape[:2]
    big, little = _font(max(16, h // 9)), _font(max(12, h // 28))
    if Image is None or big is None or little is None:
        cv2.putText(img, "preparing", (w // 3, h // 2), FONT, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return img
    pil = Image.fromarray(np.ascontiguousarray(img[:, :, ::-1]))
    draw = ImageDraw.Draw(pil, "RGBA")
    tb = draw.textbbox((0, 0), text, font=big)
    sb = draw.textbbox((0, 0), small, font=little) if small else (0, 0, 0, 0)
    bw = max(tb[2] - tb[0], sb[2] - sb[0]) + h // 10
    bh = (tb[3] - tb[1]) + (sb[3] - sb[1]) + h // 10
    x0, y0 = (w - bw) // 2, (h - bh) // 2
    draw.rectangle((x0, y0, x0 + bw, y0 + bh), fill=(0, 0, 0, 170))
    y = y0 + h // 20 - tb[1]
    draw.text(((w - (tb[2] - tb[0])) // 2 - tb[0], y), text, font=big,
              fill=(255, 255, 255, 255))
    if small:
        y += (tb[3] - tb[1]) + h // 60 + tb[1] - sb[1]
        draw.text(((w - (sb[2] - sb[0])) // 2 - sb[0], y), small,
                  font=little, fill=(210, 210, 210, 255))
    img[:] = np.asarray(pil)[:, :, ::-1]
    return img
