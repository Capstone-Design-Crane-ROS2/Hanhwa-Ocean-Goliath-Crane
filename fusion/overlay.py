"""Draw fusion results on a camera image (OpenCV + NumPy, no ROS).

Shared by fusion_overlay_node.py (live) and tools/render_overlay.py
(offline video). Input objects are fusion-objects-v1 dicts.

    fused        green box (YOLO box), "class score | front X.X m"
    camera_only  yellow box, "class score | no LiDAR"
    lidar_only   orange box (projected 3D extent of the points),
                 "UNKNOWN | front X.X m"; listed in the side panel when out
                 of the camera view
"front" = outward distance of the object's nearest point from the crane
front plane (site geometry from config/fusion/zone.yaml, not GT).
"""

import cv2
import numpy as np

COLORS = {
    "fused": (60, 220, 60),
    "camera_only": (0, 220, 255),
    "lidar_only": (0, 140, 255),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def front_distance(obj, crane_front_x, outward_sign=1.0):
    p = obj.get("nearest_point_world")
    if p is None:
        return None
    return outward_sign * (p[0] - crane_front_x)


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


def draw_frame(image_bgr, objects, camera=None, crane_front_x=None,
               outward_sign=1.0, header=None, scale=1.0):
    """Return a copy of image_bgr with the objects drawn.

    Args:
        image_bgr: (H, W, 3) uint8 at the camera resolution.
        objects: fusion-objects-v1 object dicts.
        camera: projection.Camera, needed to draw lidar_only objects.
        crane_front_x: world x of the crane front (labels show distance).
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
    # Banner first, so object labels are stacked around it.
    y = 8
    for text in list(header or []):
        _label(img, text, 8, y + 22 * (fs / 0.5), (255, 255, 255), fs, placed)
        y += line
    for obj in objects:
        src = obj["source"]
        color = COLORS.get(src, (255, 255, 255))
        dist = front_distance(obj, crane_front_x, outward_sign) \
            if crane_front_x is not None else None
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
                side.append((text, color))
                continue
        else:
            box = obj["box_xyxy"]
            score = obj.get("score")
            text = f"{obj['class']} {score:.2f}" if score is not None \
                else obj["class"]
            text += f" | {dist_txt}" if src == "fused" else " | no LiDAR"
        u0, v0, u1, v1 = (np.asarray(box, float) * scale).tolist()
        cv2.rectangle(img, (int(u0), int(v0)), (int(u1), int(v1)), color, 2)
        _label(img, text, u0, v0 - 2, color, fs, placed)

    if side:
        _label(img, "out of view:", 8, y + 22 * (fs / 0.5), (200, 200, 200),
               fs, placed)
        y += line
        for text, color in side:
            _label(img, text, 8, y + 22 * (fs / 0.5), color, fs, placed)
            y += line
    return img
