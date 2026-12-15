"""calib_colors.py [S0x ...] -> real/characters_scen.json updated from the latest Isaac render (out/real/<bag>/frames)

Per scenario and person: median garment colour (upper / lower, linear light, YOLO26m-seg mask, same regions as the
camera verifier) in the Isaac frames vs the original frames at the same stamps (original colours: verify/camera/dets),
both boxes assigned to the person by its projected track box. The Isaac frame gets make_bag's exposure gain first.
New albedo = current albedo x ratio^0.85 (clipped 0.5..2 per step).
GPU (YOLO): never run while Isaac renders.
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, D)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bagio_real as bio  # noqa: E402
import diag_people as dp  # noqa: E402

ROOT = os.path.dirname(D)
SEG = os.path.join(D, "tracks", "models", "yolo26m-seg.pt")
LUT = np.where(np.arange(256) / 255 <= 0.04045, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4)
lin = lambda x: np.where(np.asarray(x) / 255 <= 0.04045, np.asarray(x) / 255 / 12.92, ((np.asarray(x) / 255 + 0.055) / 1.055) ** 2.4)
srgb = lambda l: (255 * np.where(l <= 0.0031308, 12.92 * l, 1.055 * np.power(l, 1 / 2.4) - 0.055)).round().astype(int).tolist()


def colours(r, L):
    ds = []
    if r.boxes is None or not len(r.boxes):
        return ds
    bx = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
    mk = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else None
    for j in range(len(bx)):
        if cf[j] < 0.4:
            continue
        x1, y1, x2, y2 = bx[j]; h = y2 - y1
        cols = []
        for a0, a1 in ((0.18, 0.50), (0.55, 0.88)):
            ya, yb = max(int(y1 + a0 * h), 0), min(int(y1 + a1 * h), 720)
            xa, xb = max(int(x1 + 0.2 * (x2 - x1)), 0), min(int(math.ceil(x2 - 0.2 * (x2 - x1))), 1280)
            if yb <= ya or xb <= xa:
                cols.append([0, 0, 0, 0]); continue
            sub = mk[j, ya:yb, xa:xb] if mk is not None else np.ones((yb - ya, xb - xa), bool)
            px = L[ya:yb, xa:xb][sub]
            cols.append(list(np.median(px, 0)) + [len(px)] if len(px) else [0, 0, 0, 0])
        ds.append(list(bx[j]) + [cf[j]] + cols[0] + cols[1])
    return ds


def scenario(S, model, stride=2):
    tr = json.load(open(os.path.join(D, "tracks_refined", S + ".json"), encoding="utf-8"))
    frames = os.path.join(ROOT, "out", "real", tr["bag"], "frames")
    T = dp.load_tracks(S)
    T = {k: v for k, v in T.items() if not k.startswith("L")}
    dets = json.load(open(os.path.join(D, "verify", "camera", "dets", S + ".json")))["frames"]
    acc = {}
    for f in dets[::stride]:
        fp = os.path.join(frames, f"{f['stamp']}.png")
        if not os.path.exists(fp) or os.path.exists(fp[:-4] + "_m.png"):
            continue  # moving-rig frames keep the recorded background (not representative)
        im = np.asarray(Image.open(fp).convert("RGB"))
        # make_bag's exposure gain needs the original frame: approximate with the stored original colours' frame
        r = model.predict([im[..., ::-1].copy()], imgsz=1280, conf=0.2, classes=[0], retina_masks=True, verbose=False, half=True)[0]
        di = colours(r, LUT[im])
        pb = dp.people_boxes(T, f["stamp"])
        ao, ai = dp.assign(f["o"], pb), dp.assign(di, pb)
        bo = {p: b for p, b in zip(ao, f["o"]) if p}
        bi = {p: b for p, b in zip(ai, di) if p}
        for p in set(bo) & set(bi):
            o, i = np.array(bo[p], float), np.array(bi[p], float)
            if o[8] > 300 and i[8] > 300 and o[12] > 300 and i[12] > 300 and 0 < o[0] and o[2] < 1280:
                acc.setdefault(p, []).append(np.r_[o[5:8], i[5:8], o[9:12], i[9:12]])
    return acc


def frame_gain(S):
    """median make_bag-style gain of the scenario (Isaac -> recorded exposure), from 20 frames"""
    tr = json.load(open(os.path.join(D, "tracks_refined", S + ".json"), encoding="utf-8"))
    frames = os.path.join(ROOT, "out", "real", tr["bag"], "frames")
    G = []
    msgs = list(bio.iter_messages(bio.bag_dirs()[tr["bag"]], ["/camera/camera/color/image_raw"]))
    for mid, topic, typ, ts, b in msgs[:: max(1, len(msgs) // 20)]:
        d = bio.decode_image(b)
        fp = os.path.join(frames, f"{d['stamp_ns']}.png")
        if not os.path.exists(fp) or os.path.exists(fp[:-4] + "_m.png"):
            continue
        im = LUT[np.asarray(Image.open(fp).convert("RGB"))]
        og = LUT[d["image"]]
        sa, so = im[::4, ::4].reshape(-1, 3), og[::4, ::4].reshape(-1, 3)
        m = (np.abs(so - sa).sum(1) < 0.25 * np.maximum(sa.sum(1), 1e-3)) & (sa.sum(1) > 0.02)
        if m.sum() > 500:
            G.append(np.clip(np.median(so[m] / np.maximum(sa[m], 1e-4), 0), 0.7, 1.4))
    return np.median(G, 0) if G else np.ones(3)


if __name__ == "__main__":
    from ultralytics import YOLO
    model = YOLO(SEG)
    C = json.load(open(os.path.join(D, "characters.json")))
    cs_p = os.path.join(D, "characters_scen.json")
    CS = json.load(open(cs_p))
    report = {}
    for S in sys.argv[1:] or [f"S0{i}" for i in range(1, 10)]:
        g = frame_gain(S)
        acc = scenario(S, model)
        rep = {}
        for p, L in acc.items():
            if len(L) < 8 or p not in C:
                continue
            A = np.array(L)
            o_u, i_u, o_l, i_l = np.median(A[:, 0:3], 0), np.median(A[:, 3:6], 0) * g, np.median(A[:, 6:9], 0), np.median(A[:, 9:12], 0) * g
            ru, rl = o_u / np.maximum(i_u, 1e-4), o_l / np.maximum(i_l, 1e-4)
            cur = CS.setdefault(S, {}).setdefault(p, {"colors": dict(C[p]["colors"])})["colors"]
            for part, r in (("upper", ru), ("lower", rl)):
                base = cur.get(part, C[p]["colors"][part])
                cur[part] = srgb(np.clip(lin(base) * np.clip(r, 0.5, 2.0) ** 0.85, 0.003, 0.85))
            cur["coat"] = cur["upper"]
            rep[p] = dict(n=len(L), ratio_upper=ru.round(2).tolist(), ratio_lower=rl.round(2).tolist())
        report[S] = dict(gain=g.round(3).tolist(), people=rep)
        print(S, "gain", g.round(3), {p: (v["n"], v["ratio_upper"], v["ratio_lower"]) for p, v in rep.items()}, flush=True)
    json.dump(CS, open(cs_p, "w"), indent=1)
    json.dump(report, open(os.path.join(D, "tools", "calib_colors_report.json"), "w"), indent=1)
