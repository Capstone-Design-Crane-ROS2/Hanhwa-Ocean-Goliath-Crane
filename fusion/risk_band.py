"""Risk level caption and the risk band drawn on the overlay image (no ROS).

Input: one /risk/state message (risk/risk_node.py JSON). Used by
fusion_overlay_node.py (band across the top of /fusion/overlay) and by the
demo window (demo/crane_demo.py), so both show the same words.

    caption(state) -> (level, title, detail)
        level  NORMAL / CAUTION / WARNING / FAULT
        title  정상 / 주의 / 경고 / 점검 필요
        detail CAUTION/WARNING: representative ("dominant") object class
               (fusion label, else 물체), distance from the crane front
               (risk distance_m) and time to collision (ttc_s) when known;
               FAULT: what is missing
    draw_risk_band(img, state) -> img with a coloured band at the top

Korean text is drawn with PIL and Noto Sans CJK; without them the band is
drawn in English with OpenCV.
"""

import cv2
import numpy as np

LEVEL_TITLES = {"NORMAL": "정상", "CAUTION": "주의", "WARNING": "경고",
                "FAULT": "점검 필요"}
LEVEL_ENGLISH = {"NORMAL": "NORMAL", "CAUTION": "CAUTION",
                 "WARNING": "WARNING", "FAULT": "CHECK"}
# BGR band colours (demo window uses the same hues).
LEVEL_BGR = {"NORMAL": (62, 142, 30), "CAUTION": (5, 183, 242),
             "WARNING": (37, 48, 217), "FAULT": (163, 47, 107)}
LEVEL_TEXT_BGR = {"NORMAL": (255, 255, 255), "CAUTION": (27, 27, 27),
                  "WARNING": (255, 255, 255), "FAULT": (255, 255, 255)}
CLASS_KO = {
    "person": "사람", "car": "승용차", "truck_empty": "트럭",
    "truck_loaded": "트럭(적재)", "forklift": "지게차", "excavator": "굴착기",
    "telehandler": "텔레핸들러", "scissor_lift": "시저리프트",
    "bicycle": "자전거", "large_vehicle": "대형 차량", "bus": "버스",
    "minibus": "미니버스", "ambulance_staria": "구급차",
    "fire_pumper": "소방차", "hand_cart": "손수레",
    "drum_hand_truck": "드럼 운반차", "gas_cylinder_cart": "가스통 수레",
}
FAULT_TEXT = {"no_input": "센서 데이터가 들어오지 않습니다",
              "stale_input": "센서 데이터가 끊겼습니다",
              "not_world_frame": "좌표 변환(TF)이 없습니다",
              "assess_error": "위험 판단 중 오류가 났습니다"}
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_INDEX = 1   # Noto Sans CJK KR in the collection

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:   # pragma: no cover - PIL is in the system python
    Image = None
_fonts = {}


def object_name(obj, korean=True):
    fusion = (obj or {}).get("fusion") or {}
    cls = fusion.get("class")
    if not cls or cls == "unknown":   # LiDAR-only objects carry "unknown"
        return "물체" if korean else "object"
    return CLASS_KO.get(cls, cls) if korean else cls


def caption(state, korean=True):
    """(level, title, detail) of one /risk/state dict."""
    level = state.get("level") or "FAULT"
    if state.get("fault"):
        level = "FAULT"
    title = (LEVEL_TITLES if korean else LEVEL_ENGLISH).get(level, level)
    if level == "FAULT":
        reason = (state.get("fault") or {}).get("reason", "")
        detail = FAULT_TEXT.get(reason, reason) if korean else reason
        return level, title, detail
    dominant = state.get("dominant")
    if level == "NORMAL" or dominant is None:
        return level, title, ""
    parts = [object_name(dominant, korean)]
    if dominant.get("distance_m") is not None:
        d = max(0.0, dominant["distance_m"])
        parts.append(f"크레인 앞 {d:.1f} m" if korean else f"front {d:.1f} m")
    if dominant.get("ttc_s") is not None:
        t = dominant["ttc_s"]
        parts.append(f"충돌까지 {t:.1f}초" if korean else f"TTC {t:.1f} s")
    return level, title, " · ".join(parts) if korean else " | ".join(parts)


def _font(size):
    if size not in _fonts:
        try:
            _fonts[size] = ImageFont.truetype(FONT_PATH, size,
                                              index=FONT_INDEX)
        except (OSError, AttributeError):
            _fonts[size] = None
    return _fonts[size]


def draw_risk_band(img, state, height_frac=0.12):
    """Draw the band in place across the top of img (BGR) and return img.
    state None: grey band "위험 단계 수신 대기"."""
    h, w = img.shape[:2]
    band_h = max(28, int(h * height_frac))
    if state is None:
        level, title, detail = "NONE", "위험 단계 수신 대기", ""
        bg, fg = (71, 63, 58), (218, 212, 208)
    else:
        level, title, detail = caption(state)
        bg, fg = LEVEL_BGR[level], LEVEL_TEXT_BGR[level]
    img[:band_h] = bg
    big, small = _font(int(band_h * 0.62)), _font(int(band_h * 0.38))
    if Image is not None and big is not None and small is not None:
        pil = Image.fromarray(np.ascontiguousarray(img[:band_h, :, ::-1]))
        draw = ImageDraw.Draw(pil)
        rgb = fg[::-1]
        x = int(band_h * 0.35)
        box = draw.textbbox((0, 0), title, font=big)
        draw.text((x, (band_h - (box[3] - box[1])) // 2 - box[1]), title,
                  font=big, fill=rgb)
        if detail:
            x += box[2] + int(band_h * 0.5)
            box = draw.textbbox((0, 0), detail, font=small)
            draw.text((x, (band_h - (box[3] - box[1])) // 2 - box[1]),
                      detail, font=small, fill=rgb)
        img[:band_h] = np.asarray(pil)[:, :, ::-1]
        return img
    # Fallback: English with OpenCV (no Hangul glyphs there).
    if state is None:
        text = "waiting for risk state"
    else:
        _, title, detail = caption(state, korean=False)
        text = f"{title}  {detail}".strip()
    scale = band_h / 40.0
    cv2.putText(img, text, (int(band_h * 0.35), int(band_h * 0.72)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 2, cv2.LINE_AA)
    return img
