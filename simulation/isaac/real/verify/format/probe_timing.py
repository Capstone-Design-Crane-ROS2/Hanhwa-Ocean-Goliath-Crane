"""Sharper person-timing probe (complements align_check.py): foreground masks instead of whole-frame MAD.

For both bags: gray, 4x4 block mean, minus per-pixel temporal median -> foreground mask |x| > THR.
Curve over d = -D..D of mean IoU(mask_isaac[k], mask_orig[k+d]) over frames whose original mask covers > MIN_FG.
Reports the integer argmax and the parabolic sub-frame vertex, the per-frame argmax histogram, and the offset in ms
(median camera frame interval from header stamps). The 40 ms CAM_LEAD should show up here as a ~+0.9 frame
change vs a lagging build.

python probe_timing.py <Sxx> [...] -> results/<bag>.timing.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_bag import SRC, ISA, OUT, find_bag, ro, p_image  # noqa: E402

D, THR, MIN_FG, B = 5, 15.0, 0.002, 4


def small(b):
    d = p_image(b)
    a = np.frombuffer(b, np.uint8, d["n"], d["off"]).reshape(d["h"], d["w"], 3).astype(np.float32).mean(2)
    h, w = d["h"] // B * B, d["w"] // B * B
    return a[:h, :w].reshape(h // B, B, w // B, B).mean((1, 3))


def stamps(c, tid):
    out = []
    for (b,) in c.execute("select data from messages where topic_id=? order by id", (tid,)):
        sec, nsec = np.frombuffer(b, "<i4", 1, 4)[0], np.frombuffer(b, "<u4", 1, 8)[0]
        out.append(int(sec) * 1_000_000_000 + int(nsec))
    return np.array(out)


def vertex(c, fn):
    j = int(fn(c))
    v = float(j)
    if 0 < j < len(c) - 1:
        den = c[j - 1] - 2 * c[j] + c[j + 1]
        if den != 0:
            v = j + 0.5 * (c[j - 1] - c[j + 1]) / den
    return j - len(c) // 2, v - len(c) // 2


def main(scen):
    _, bag, od = find_bag(scen, SRC)
    _, _, idir = find_bag(scen, ISA)
    m = {}
    for side, d in (("o", od), ("i", idir)):
        c = ro(os.path.join(d, "bag_0.db3"))
        tid = c.execute("select id from topics where name like '%image_raw'").fetchone()[0]
        x = np.stack([small(b) for (b,) in c.execute("select data from messages where topic_id=? order by id",
                                                      (tid,))])
        if side == "o":
            st = stamps(c, tid)
        c.close()
        m[side] = np.abs(x - np.median(x, 0)) > THR
    o, i = m["o"], m["i"]
    n = len(o)
    fg = o.mean((1, 2))
    ks = np.array([k for k in range(D, n - D) if fg[k] > MIN_FG])
    out = dict(bag=bag, frames=n, frames_tested=int(len(ks)), thr=THR, block=B,
               frame_interval_ms_median=float(np.median(np.diff(st)) / 1e6))
    if len(ks) < 10:
        out["note"] = "too few frames with foreground (no people?)"
    else:
        M = np.empty((len(ks), 2 * D + 1))
        for r, k in enumerate(ks):
            for j, d in enumerate(range(-D, D + 1)):
                a, b = i[k], o[k + d]
                M[r, j] = (a & b).sum() / max((a | b).sum(), 1)
        curve = M.mean(0)
        jj, vv = vertex(curve, np.argmax)
        am = M.argmax(1) - D
        out.update(iou_curve=[round(float(x), 4) for x in curve], argmax=jj, vertex=round(vv, 3),
                   vertex_ms=round(vv * out["frame_interval_ms_median"], 1),
                   per_frame_argmax_hist={int(v): int(c) for v, c in zip(*np.unique(am, return_counts=True))},
                   per_frame_argmax_median=float(np.median(am)), fg_frac_orig_median=float(np.median(fg[ks])),
                   fg_frac_isaac_median=float(np.median(i[ks].mean((1, 2)))))
    with open(os.path.join(OUT, bag + ".timing.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "iou_curve"}))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
