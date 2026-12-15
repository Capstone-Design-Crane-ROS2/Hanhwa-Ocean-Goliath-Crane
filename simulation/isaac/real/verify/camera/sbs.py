"""Uncaptioned side-by-side sheets (no boxes, no text): original | Isaac.

  python sbs.py   -> sheets/S03_squat_sbs.jpg (full frames), sheets/S08_edge_sbs.jpg (bottom-right crops)
"""
import sys, os
sys.dont_write_bytecode = True
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vc  # noqa


def grab(S, times, crop=None, width=800):
    want = sorted(times); rows = []
    for k, st, t, o, i in vc.iter_pairs(S, every=True):
        if want and t >= want[0] - 0.02:
            want.pop(0)
            a, b = o[..., ::-1], i[..., ::-1]
            if crop:
                x0, x1, y0, y1 = crop; a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
            h = int(width * a.shape[0] / a.shape[1])
            a = cv2.resize(np.ascontiguousarray(a), (width, h), interpolation=cv2.INTER_AREA if a.shape[1] > width else cv2.INTER_CUBIC)
            b = cv2.resize(np.ascontiguousarray(b), (width, h), interpolation=cv2.INTER_AREA if b.shape[1] > width else cv2.INTER_CUBIC)
            rows.append(np.concatenate([a, np.full((h, 6, 3), 255, np.uint8), b], 1))
            rows.append(np.full((6, 2 * width + 6, 3), 255, np.uint8))
        if not want: break
    return np.concatenate(rows[:-1], 0)


cv2.imwrite(os.path.join(vc.SHD, "S03_squat_sbs.jpg"), grab("S03", [75.3, 78.5, 82.3, 85.7, 89.9]), [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.imwrite(os.path.join(vc.SHD, "S08_edge_sbs.jpg"), grab("S08", [282.4, 289.7, 297.1, 313.6, 330.0], crop=(780, 1280, 380, 720), width=600),
            [cv2.IMWRITE_JPEG_QUALITY, 90])
print("sbs ok")
