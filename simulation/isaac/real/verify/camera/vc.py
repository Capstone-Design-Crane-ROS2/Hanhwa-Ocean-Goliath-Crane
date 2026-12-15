"""Camera verification: original real recording vs Isaac re-created bag (per scenario).

  python vc.py S04 det      # GPU: YOLO person detection (+ per-detection mask colours) on sampled frames -> dets/S04.json
  python vc.py S04 bg       # CPU: background metrics (needs dets for person masks; without dets -> full frame only)
  python vc.py S04 sheet    # CPU: contact sheets (+ crops)
  python vc.py S04 video    # CPU: side-by-side MP4
Everything is written under this folder only.
"""
import sys, os, json, math
sys.dont_write_bytecode = True
import numpy as np
import cv2
# paths: folders of this repository unless set in the environment (see README)
_ISAAC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(_ISAAC_DIR, "real")
sys.path.insert(0, REAL)
sys.path.insert(0, os.path.join(REAL, "tracks"))
import bagio_real as bio  # noqa
import common as tc  # noqa  (tracks/common.py: projection + rig pose)

SRC = bio.SRC
ISAAC = os.path.join(_ISAAC_DIR, "out", "real_bags")
SEG = os.path.join(_ISAAC_DIR, "real", "tracks", "models", "yolo26m-seg.pt")
SHORT = {"S03", "S06", "S07"}
OUTD = os.path.join(HERE, "out"); DETD = os.path.join(HERE, "dets"); SHD = os.path.join(HERE, "sheets"); VID = os.path.join(HERE, "video")
for d in (OUTD, DETD, SHD, VID): os.makedirs(d, exist_ok=True)
REC0 = 1795072344247819264  # recording start (rig_pose.json)

LUT = np.where(np.arange(256) / 255 <= 0.04045, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4)


def scen_info(S):
    for d in sorted(os.listdir(SRC)):
        if d.startswith(S + "_"):
            b = [x for x in os.listdir(os.path.join(SRC, d)) if os.path.isdir(os.path.join(SRC, d, x))][0]
            return d, b, os.path.join(SRC, d, b), os.path.join(ISAAC, d, b, "bag")
    raise KeyError(S)


def iter_pairs(S, stride=None, every=False):
    """yield (k, stamp, t_rec_s, orig_rgb, isaac_rgb) for sampled frames (by index in the original bag)."""
    d, b, od, idir = scen_info(S)
    if stride is None: stride = 1 if S in SHORT else 5
    oi = bio.iter_messages(os.path.join(od, "bag"), [bio.T_IMAGE])
    ii = bio.iter_messages(idir, [bio.T_IMAGE])
    k = 0
    for (_, _, _, _, bo), (_, _, _, _, bi) in zip(oi, ii):
        if every or k % stride == 0:
            do, di = bio.decode_image(bo), bio.decode_image(bi)
            assert do["stamp_ns"] == di["stamp_ns"], (do["stamp_ns"], di["stamp_ns"])
            yield k, do["stamp_ns"], (do["stamp_ns"] - REC0) / 1e9, do["image"], di["image"]
        k += 1


# ------------------------------------------------------------------ detection
def det(S):
    from ultralytics import YOLO
    m = YOLO(SEG)
    out = []
    dev = os.environ.get("VC_DEVICE")  # e.g. "cpu" when the GPU is reserved for training
    # VC_REUSE_ORIG=<dets dir>: take the ORIGINAL-image detections from an earlier run (same originals, same model)
    # and run the detector on the Isaac image only (halves CPU time)
    ro = os.environ.get("VC_REUSE_ORIG")
    RO = {f["k"]: f for f in json.load(open(os.path.join(ro, S + ".json")))["frames"]} if ro else {}
    for k, st, t, o, i in iter_pairs(S):
        prev = RO.get(k)
        imgs = [i[..., ::-1].copy()] if prev is not None else [o[..., ::-1].copy(), i[..., ::-1].copy()]
        rs = m.predict(imgs, imgsz=1280, conf=0.2, classes=[0], retina_masks=True,
                       verbose=False, half=(dev != "cpu"), **({"device": dev} if dev else {}))
        rec = {"k": k, "stamp": st, "t": round(t, 4)}
        if prev is not None:
            assert prev["stamp"] == st; rec["o"] = prev["o"]
        pairs = (("i", rs[0], i),) if prev is not None else (("o", rs[0], o), ("i", rs[1], i))
        for name, r, img in pairs:
            L = LUT[img]
            ds = []
            if r.boxes is not None and len(r.boxes):
                bx = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
                mk = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else None
                for j in range(len(bx)):
                    x1, y1, x2, y2 = bx[j]; h = y2 - y1
                    e = [round(float(v), 1) for v in bx[j]] + [round(float(cf[j]), 3)]
                    cols = []
                    for a0, a1 in ((0.18, 0.50), (0.55, 0.88)):
                        ya, yb = int(y1 + a0 * h), int(y1 + a1 * h)
                        xa, xb = int(x1 + 0.2 * (x2 - x1)), int(math.ceil(x2 - 0.2 * (x2 - x1)))
                        ya, yb = max(ya, 0), min(yb, 720); xa, xb = max(xa, 0), min(xb, 1280)
                        if yb <= ya or xb <= xa: cols.append([0, 0, 0, 0]); continue
                        sub = mk[j, ya:yb, xa:xb] if mk is not None else np.ones((yb - ya, xb - xa), bool)
                        px = L[ya:yb, xa:xb][sub]
                        cols.append([round(float(v), 5) for v in np.median(px, 0)] + [int(len(px))] if len(px) else [0, 0, 0, 0])
                    ds.append(e + cols[0] + cols[1])
            rec[name] = ds
        out.append(rec)
        if len(out) % 50 == 0: print(S, len(out), flush=True)
    json.dump({"scenario": S, "fields": "x1 y1 x2 y2 conf | upper lin r g b npx | lower lin r g b npx", "frames": out},
              open(os.path.join(DETD, S + ".json"), "w"))
    print(S, "det done", len(out))


def load_dets(S):
    p = os.path.join(DETD, S + ".json")
    if not os.path.exists(p): return None
    return {f["k"]: f for f in json.load(open(p))["frames"]}


# ------------------------------------------------------------------ background
def gauss(x): return cv2.GaussianBlur(x, (11, 11), 1.5)


def ssim_map(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = gauss(a), gauss(b)
    saa = gauss(a * a) - ma * ma; sbb = gauss(b * b) - mb * mb; sab = gauss(a * b) - ma * mb
    return ((2 * ma * mb + C1) * (2 * sab + C2)) / ((ma * ma + mb * mb + C1) * (saa + sbb + C2))


def person_mask(f):
    M = np.zeros((720, 1280), bool)
    if f is None: return M
    for key in ("o", "i"):
        for d in f[key]:
            if d[4] < 0.2: continue
            x1, y1, x2, y2 = d[:4]; w, h = x2 - x1, y2 - y1
            xa, xb = int(max(0, x1 - 0.25 * w - 6)), int(min(1280, x2 + 0.25 * w + 6))
            ya, yb = int(max(0, y1 - 0.08 * h - 6)), int(min(720, y2 + 0.15 * h + 6))
            M[ya:yb, xa:xb] = True
    return M


def bg(S):
    D = load_dets(S)
    rows = []
    acc = np.zeros((720, 1280)); cnt = np.zeros((720, 1280))
    for k, st, t, o, i in iter_pairs(S):
        f = D.get(k) if D else None
        P = person_mask(f)
        M = ~P
        M[:6] = False; M[-6:] = False; M[:, :6] = False; M[:, -6:] = False
        go = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY); gi = cv2.cvtColor(i, cv2.COLOR_RGB2GRAY)
        diff = np.abs(o.astype(np.int16) - i.astype(np.int16)).mean(-1)
        sm = ssim_map(go, gi)
        Me = cv2.erode(M.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        mse = float(((o.astype(np.float64) - i.astype(np.float64)) ** 2)[M].mean())
        lo, li = LUT[o][M], LUT[i][M]
        r = {"k": k, "t": round(t, 3), "bg_frac": round(float(M.mean()), 4),
             "mae": round(float(diff[M].mean()), 3), "psnr": round(10 * math.log10(255 ** 2 / max(mse, 1e-9)), 3),
             "ssim": round(float(sm[Me].mean()), 4),
             "ratio_rgb": [round(float(v), 4) for v in li.mean(0) / np.maximum(lo.mean(0), 1e-9)],
             "mae_full": round(float(diff.mean()), 3), "ssim_full": round(float(sm.mean()), 4),
             "frac_px_diff_gt20": round(float((diff[M] > 20).mean()), 4)}
        # regions: top 1/3 (far field: buildings, fence, trees, far court) vs bottom 2/3 (near ground)
        for name, sl in (("top", slice(0, 240)), ("bottom", slice(240, 720))):
            mm = M[sl]
            r["mae_" + name] = round(float(diff[sl][mm].mean()), 3) if mm.any() else None
            r["ssim_" + name] = round(float(sm[sl][Me[sl]].mean()), 4) if Me[sl].any() else None
        rows.append(r)
        acc[M] += diff[M]; cnt[M] += 1
    hm = acc / np.maximum(cnt, 1)
    cv2.imwrite(os.path.join(SHD, f"{S}_bg_absdiff_heatmap.jpg"),
                cv2.applyColorMap(np.clip(hm * 255 / 40, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
    json.dump({"scenario": S, "masked_with_dets": D is not None, "frames": rows}, open(os.path.join(OUTD, f"{S}_bg.json"), "w"))
    a = lambda key: np.array([r[key] for r in rows if r[key] is not None], float)
    print(S, "bg frames", len(rows), "mae", np.median(a("mae")), "psnr", np.median(a("psnr")), "ssim", np.median(a("ssim")))


# ------------------------------------------------------------------ sheets / video
def draw(img, ds, col):
    im = img[..., ::-1].copy()
    for d in ds or []:
        if d[4] < 0.4: continue
        cv2.rectangle(im, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), col, 2)
        cv2.putText(im, f"{d[4]:.2f}", (int(d[0]), int(d[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return im


SHEET_T = {"S01": [1, 10, 20, 26, 29, 32, 35, 38, 40.5], "S02": [42, 45, 48, 52, 60, 70],
           "S09": [331.5, 334, 337, 340, 350, 360, 370, 380]}


def sheet(S):
    D = load_dets(S) or {}
    d, b, od, idir = scen_info(S)
    sc = json.load(open(os.path.join(od, "scenario_info.json"), encoding="utf-8"))
    ks = sorted(D.keys())
    allp = list(iter_pairs(S, every=True)) if False else None
    # pick target times
    import csv
    ts = [float(r["t_from_recording_start_s"]) for r in csv.DictReader(open(os.path.join(od, "timestamps_color.csv"), encoding="utf-8"))]
    tt = SHEET_T.get(S) or list(np.linspace(ts[0] + 1, ts[-1] - 1, 6))
    want = sorted({min(ks or range(len(ts)), key=lambda k: abs(ts[k] - x)) for x in tt if ts[0] - 0.5 <= x <= ts[-1] + 0.5})
    rows = []; crops = []
    for k, st, t, o, i in iter_pairs(S, every=True):
        if k not in want: continue
        f = D.get(k, {})
        a = draw(o, f.get("o"), (0, 255, 0)); c = draw(i, f.get("i"), (255, 0, 255))
        no = sum(1 for x in f.get("o", []) if x[4] >= 0.4); ni = sum(1 for x in f.get("i", []) if x[4] >= 0.4)
        row = np.concatenate([cv2.resize(a, (800, 450), interpolation=cv2.INTER_AREA), np.full((450, 6, 3), 255, np.uint8),
                              cv2.resize(c, (800, 450), interpolation=cv2.INTER_AREA)], 1)
        cv2.putText(row, f"{S} t={t:.1f}s k={k} ORIG n={no}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(row, f"ISAAC n={ni}", (814, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows.append(row)
        # person crop pairs (by matching)
        mo = [x for x in f.get("o", []) if x[4] >= 0.4]; mi = [x for x in f.get("i", []) if x[4] >= 0.4]
        for p, q, iou in match(mo, mi, 0.1):
            x1 = int(min(p[0], q[0])); y1 = int(min(p[1], q[1])); x2 = int(max(p[2], q[2])); y2 = int(max(p[3], q[3]))
            pad = int(0.15 * (y2 - y1)) + 4
            x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(1280, x2 + pad), min(720, y2 + pad)
            co, ci = o[y1:y2, x1:x2, ::-1], i[y1:y2, x1:x2, ::-1]
            s = 220 / max(1, y2 - y1)
            co = cv2.resize(co, (max(1, int((x2 - x1) * s)), 220)); ci = cv2.resize(ci, (max(1, int((x2 - x1) * s)), 220))
            crops.append((t, np.concatenate([co, np.full((220, 3, 3), 255, np.uint8), ci], 1)))
    if rows:
        cv2.imwrite(os.path.join(SHD, f"{S}_sheet.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if crops:
        # pack crops into rows of width <= 1800
        lines, cur, wsum = [], [], 0
        for t, c in crops:
            if wsum + c.shape[1] + 10 > 1800 and cur:
                lines.append(cur); cur, wsum = [], 0
            cur.append(c); wsum += c.shape[1] + 10
        if cur: lines.append(cur)
        imgs = []
        for L in lines:
            r = np.full((230, 1800, 3), 40, np.uint8); x = 0
            for c in L:
                r[5:225, x:x + c.shape[1]] = c; x += c.shape[1] + 10
            imgs.append(r)
        cv2.imwrite(os.path.join(SHD, f"{S}_crops.jpg"), np.concatenate(imgs, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(S, "sheet", len(rows), "crops", len(crops))


def video(S, t0=None, t1=None):
    fn = os.path.join(VID, f"{S}_orig_vs_isaac.mp4")
    vw = cv2.VideoWriter(fn, cv2.VideoWriter_fourcc(*"mp4v"), 22, (1280, 360))
    n = 0
    for k, st, t, o, i in iter_pairs(S, every=True):
        if (t0 is not None and t < t0) or (t1 is not None and t > t1): continue
        fr = np.concatenate([cv2.resize(o[..., ::-1], (640, 360), interpolation=cv2.INTER_AREA),
                             cv2.resize(i[..., ::-1], (640, 360), interpolation=cv2.INTER_AREA)], 1)
        cv2.putText(fr, f"ORIG {S} t={t:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(fr, "ISAAC", (646, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        vw.write(fr); n += 1
    vw.release(); print(S, "video frames", n, fn)


# ------------------------------------------------------------------ matching
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def hungarian(C):
    """min-cost assignment for rectangular cost matrix -> list of (r, c)."""
    C = np.asarray(C, float); n, m = C.shape
    tr = False
    if n > m: C = C.T; n, m = m, n; tr = True
    INF = 1e18
    u = [0.0] * (n + 1); v = [0.0] * (m + 1); p = [0] * (m + 1); way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minv = [INF] * (m + 1); used = [False] * (m + 1)
        while True:
            used[j0] = True; i0 = p[j0]; delta = INF; j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = C[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]: minv[j] = cur; way[j] = j0
                    if minv[j] < delta: delta = minv[j]; j1 = j
            for j in range(m + 1):
                if used[j]: u[p[j]] += delta; v[j] -= delta
                else: minv[j] -= delta
            j0 = j1
            if p[j0] == 0: break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0: break
    res = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j] != 0]
    return [(c, r) for r, c in res] if tr else res


def match(A, B, thr):
    if not A or not B: return []
    C = np.array([[1 - iou(a, b) for b in B] for a in A])
    return [(A[r], B[c], 1 - C[r, c]) for r, c in hungarian(C) if 1 - C[r, c] >= thr]


if __name__ == "__main__":
    S, what = sys.argv[1], sys.argv[2:]
    for w in what:
        {"det": det, "bg": bg, "sheet": sheet, "video": video}[w](S)
