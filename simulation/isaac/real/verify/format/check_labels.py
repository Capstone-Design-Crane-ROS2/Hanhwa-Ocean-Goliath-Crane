"""labels_isaac.json + bag/ directory check for the Isaac bags (read-only).

* labels_isaac.json lives beside bag/ (not inside it), has {"format", "frames": {stamp_ns: [[pid, x1, y1, x2, y2,
  visible_px, visible_fraction], ...]}}, and its frame keys are exactly the header stamps of the Isaac bag's
  /camera/camera/color/image_raw messages (every image stamp covered, no extra keys).
* every box: numeric, 0 <= x1 <= x2 <= 1280, 0 <= y1 <= y2 <= 720, non-empty, visible_px in (0, box area],
  visible_fraction in (0, 1], pid a string, no pid twice in one frame.
* generator report: label_frames == images_from_isaac == image count, label_frames_missing == 0, images_missing == 0.
* bag/ holds exactly the files of the original bag/ (bag_0.db3, metadata.yaml); nothing else.

python check_labels.py <Sxx> [...] -> results/<bag>.labels.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_bag import SRC, ISA, OUT, find_bag, ro  # noqa: E402

W, H = 1280, 720


def image_stamps(db):
    c = ro(db)
    tid = c.execute("select id from topics where name='/camera/camera/color/image_raw'").fetchone()[0]
    st = []
    for (b,) in c.execute("select data from messages where topic_id=? order by id", (tid,)):
        sec, nsec = np.frombuffer(b, "<i4", 1, 4)[0], np.frombuffer(b, "<u4", 1, 8)[0]
        st.append(int(sec) * 1_000_000_000 + int(nsec))
    c.close()
    return st


def main(scen):
    _, bag, od = find_bag(scen, SRC)
    _, _, idir = find_bag(scen, ISA)
    top = os.path.dirname(idir)
    out = dict(bag=bag, problems=[])
    P = out["problems"]
    # bag/ contents vs original bag/
    fi, fo = sorted(os.listdir(idir)), sorted(os.listdir(od))
    out["bag_dir_files"] = fi
    out["bag_dir_equal_to_orig"] = fi == fo
    if fi != fo:
        P.append("bag/ files %s != original %s" % (fi, fo))
    out["beside_bag"] = sorted(os.listdir(top))
    lp = os.path.join(top, "labels_isaac.json")
    if not os.path.exists(lp):
        P.append("labels_isaac.json missing beside bag/")
    if os.path.exists(os.path.join(idir, "labels_isaac.json")):
        P.append("labels_isaac.json inside bag/")
    rep = json.load(open(os.path.join(top, "isaac_bag_report.json"), encoding="utf-8"))
    st = image_stamps(os.path.join(idir, "bag_0.db3"))
    n = len(st)
    out["images"] = n
    out["report"] = {k: rep.get(k) for k in ("images_from_isaac", "images_missing", "label_frames",
                                             "label_frames_missing")}
    if not (rep.get("label_frames") == rep.get("images_from_isaac") == n):
        P.append("report label_frames %s / images_from_isaac %s / bag images %d differ"
                 % (rep.get("label_frames"), rep.get("images_from_isaac"), n))
    if rep.get("label_frames_missing") != 0:
        P.append("report label_frames_missing = %s" % rep.get("label_frames_missing"))
    if rep.get("images_missing") != 0:
        P.append("report images_missing = %s" % rep.get("images_missing"))
    if os.path.exists(lp):
        L = json.load(open(lp, encoding="utf-8"))
        if set(L) != {"format", "frames"}:
            P.append("top-level keys %s" % sorted(L))
        fr = L.get("frames", {})
        keys = {int(k) for k in fr}
        miss, extra = sorted(set(st) - keys), sorted(keys - set(st))
        out.update(label_frames=len(fr), stamps_missing=len(miss), stamps_extra=len(extra),
                   duplicate_image_stamps=n - len(set(st)))
        if miss:
            P.append("%d image stamps without labels (e.g. %s)" % (len(miss), miss[:3]))
        if extra:
            P.append("%d label stamps not in the bag (e.g. %s)" % (len(extra), extra[:3]))
        nb, bad, empty_frames, x2m, y2m, x1m, y1m, pids, vf = 0, [], 0, 0, 0, W, H, set(), []
        for k, boxes in fr.items():
            if not isinstance(boxes, list):
                bad.append((k, "not a list"))
                continue
            if not boxes:
                empty_frames += 1
            seen = set()
            for bx in boxes:
                nb += 1
                ok = isinstance(bx, list) and len(bx) == 7 and isinstance(bx[0], str) and all(
                    isinstance(v, (int, float)) and np.isfinite(v) for v in bx[1:])
                if not ok:
                    bad.append((k, bx))
                    continue
                pid, x1, y1, x2, y2, vp, f = bx
                pids.add(pid)
                vf.append(f)
                x1m, y1m, x2m, y2m = min(x1m, x1), min(y1m, y1), max(x2m, x2), max(y2m, y2)
                if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
                    bad.append((k, bx))
                elif not (0 < vp <= (x2 - x1 + 1) * (y2 - y1 + 1)) or not (0 < f <= 1):
                    bad.append((k, bx))
                if pid in seen:
                    bad.append((k, "duplicate " + pid))
                seen.add(pid)
        out.update(boxes=nb, bad_boxes=len(bad), bad_examples=[str(b)[:200] for b in bad[:5]],
                   frames_without_boxes=empty_frames, box_extent=dict(x1_min=x1m, y1_min=y1m, x2_max=x2m, y2_max=y2m),
                   pids=sorted(pids), visible_fraction_median=float(np.median(vf)) if vf else None)
        if bad:
            P.append("%d invalid boxes" % len(bad))
    out["pass"] = not P
    with open(os.path.join(OUT, bag + ".labels.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("pids", "beside_bag")}, ensure_ascii=False))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
