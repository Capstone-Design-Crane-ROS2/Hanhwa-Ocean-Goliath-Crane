"""Pass 1: YOLO26m-pose + BoT-SORT over the whole recording (S01..S09 back-to-back) + colour features."""
from common import *
import cv2, pickle, time, torch
from ultralytics import YOLO

def imread(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)

def region_feats(img, box, kp):
    """kp: 17x3 (x,y,conf). returns dict of median RGB + HSV hists for upper/lower/shoes/hair."""
    x1, y1, x2, y2 = box
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    def ok(i, c=0.5): return kp[i, 2] > c
    regs = {}
    # upper torso
    if ok(5) and ok(6) and ok(11) and ok(12):
        pts = kp[[5, 6, 12, 11], :2]
        c = pts.mean(0); pts = c + 0.75 * (pts - c)
        regs['upper'] = ('poly', pts)
    elif ok(5) and ok(6):
        sx = np.sort(kp[[5, 6], 0]); sy = kp[[5, 6], 1].mean()
        regs['upper'] = ('rect', (sx[0] + 0.1 * (sx[1] - sx[0]), sy + 0.1 * bh, sx[1] - 0.1 * (sx[1] - sx[0]), min(sy + 0.35 * bh, y2)))
    else:
        regs['upper'] = ('rect', (x1 + 0.3 * bw, y1 + 0.25 * bh, x2 - 0.3 * bw, y1 + 0.5 * bh))
    # lower body (thighs+shins)
    if ok(11) and ok(12) and (ok(13) or ok(14)):
        hy = kp[[11, 12], 1].mean()
        ky = kp[[i for i in (13, 14) if ok(i)], 1].mean()
        ay = kp[[i for i in (15, 16) if ok(i)], 1].mean() if (ok(15) or ok(16)) else ky + (ky - hy)
        xs = kp[[i for i in (11, 12, 13, 14) if ok(i)], 0]
        xm = xs.mean(); hw = max(0.5 * (xs.max() - xs.min()), 0.08 * bw)
        regs['lower'] = ('rect', (xm - 0.7 * hw, hy + 0.15 * (ay - hy), xm + 0.7 * hw, ay - 0.1 * (ay - hy)))
    else:
        regs['lower'] = ('rect', (x1 + 0.3 * bw, y1 + 0.6 * bh, x2 - 0.3 * bw, y1 + 0.88 * bh))
    # shoes
    sh = []
    for a, k in ((15, 13), (16, 14)):
        if ok(a):
            L = np.hypot(*(kp[a, :2] - kp[k, :2])) if ok(k) else 0.12 * bh
            r = max(0.18 * L, 3)
            sh.append((kp[a, 0] - r, kp[a, 1], kp[a, 0] + r, kp[a, 1] + 1.6 * r))
    regs['shoes'] = ('rects', sh) if sh else ('rect', (x1 + 0.25 * bw, y2 - 0.05 * bh, x2 - 0.25 * bw, y2))
    # hair: from bbox top to eye line, around head centre
    head = [i for i in range(5) if ok(i, 0.4)]
    if head:
        hx = kp[head, 0].mean(); ey = kp[head, 1].min()
        hwid = max(np.ptp(kp[head, 0]) if len(head) > 1 else 0, 0.12 * bw)
        top = y1
        regs['hair'] = ('rect', (hx - 0.6 * hwid, top + 0.15 * max(ey - top, 2), hx + 0.6 * hwid, ey - 0.15 * max(ey - top, 2)))
    else:
        regs['hair'] = ('rect', (x1 + 0.35 * bw, y1, x2 - 0.35 * bw, y1 + 0.07 * bh))
    out = {}
    hsv = None
    for name, (kind, g) in regs.items():
        m = np.zeros((h, w), np.uint8)
        if kind == 'poly':
            cv2.fillPoly(m, [np.round(g).astype(np.int32)], 1)
        else:
            for r in ([g] if kind == 'rect' else g):
                a, b, c, d = [int(round(v)) for v in r]
                a, c = max(a, 0), min(c, w); b, d = max(b, 0), min(d, h)
                if c > a and d > b: m[b:d, a:c] = 1
        sel = m.astype(bool)
        n = int(sel.sum())
        if n < 6:
            out[name] = (np.full(3, np.nan, np.float32), None, n); continue
        px = img[sel]  # BGR
        med = np.median(px, 0)[::-1].astype(np.float32)  # RGB
        hist = None
        if name in ('upper', 'lower'):
            if hsv is None:
                hsv = cv2.cvtColor(img[int(max(y1,0)):int(min(y2,h)), int(max(x1,0)):int(min(x2,w))], cv2.COLOR_BGR2HSV) if False else None
            p = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
            # 8 hue x 3 sat x 4 val; low-sat pixels go to a grey axis (val bins)
            hb = np.minimum((p[:, 0] / 180 * 8).astype(int), 7)
            sb = np.minimum((p[:, 1] / 256 * 3).astype(int), 2)
            vb = np.minimum((p[:, 2] / 256 * 4).astype(int), 3)
            idx = np.where(sb == 0, 96 + vb, hb * 12 + sb * 4 + vb)
            hist = np.bincount(idx, minlength=100).astype(np.float32); hist /= hist.sum()
        out[name] = (med, hist, n)
    return out

def main():
    model = YOLO(os.path.join(OUT, 'models', 'yolo26m-pose.pt'))
    rows = []
    t0 = time.time(); nf = 0
    for si, (d, b, p) in enumerate(scenarios()):
        cs = read_csv(os.path.join(p, 'timestamps_color.csv'))
        for fi, r in enumerate(cs):
            img = imread(os.path.join(p, r['file'].replace('/', os.sep)))
            stamp = int(r['header_stamp_ns'])
            res = model.track(img, persist=True, imgsz=1280, conf=0.15, iou=0.6, tracker='botsort.yaml', verbose=False, half=True, classes=[0])[0]
            nf += 1
            if res.boxes is None or len(res.boxes) == 0: continue
            bx = res.boxes.xyxy.cpu().numpy(); cf = res.boxes.conf.cpu().numpy()
            ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else -np.ones(len(bx), int)
            kp = res.keypoints.data.cpu().numpy()  # n,17,3
            for j in range(len(bx)):
                f = region_feats(img, bx[j], kp[j])
                rows.append(dict(si=si, fi=fi, t=stamp, tid=int(ids[j]), box=bx[j].astype(np.float32), conf=float(cf[j]), kp=kp[j].astype(np.float32),
                                 col={k: v[0] for k, v in f.items()}, hist_u=f['upper'][1], hist_l=f['lower'][1], npx={k: v[2] for k, v in f.items()}))
            if nf % 500 == 0:
                print(f'{nf} frames {time.time()-t0:.0f}s dets {len(rows)} gpu {torch.cuda.max_memory_allocated()/1e9:.2f}GB', flush=True)
        print('done', d.encode('ascii','ignore'), nf, flush=True)
    pickle.dump(rows, open(os.path.join(OUT, 'cache', 'dets.pkl'), 'wb'))
    print('total', nf, len(rows), time.time() - t0)

if __name__ == '__main__':
    main()
