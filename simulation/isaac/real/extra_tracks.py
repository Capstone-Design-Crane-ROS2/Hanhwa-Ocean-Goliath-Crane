"""extra_tracks.py [S0x ...] -> adds LiDAR-only people (ids L01, L02, ...) to real/tracks_refined/<Sxx>.json

The camera tracks miss people the camera cannot see: beside / behind the rig (outside the 70 deg view) and at the
field edges. The original LiDAR sees them, and so far their real returns were kept unchanged while the Isaac scene had
nobody there. Here they become Isaac people too:
  * above-ground returns (z 0.3..2.2 m) of every original scan, minus the static background (0.25 m cells occupied in
    >= 30 % of the 1-s windows of >= 5 of the 9 scenarios: poles, the cart, the stand) and minus everything within
    0.9 m of a tracked person;
  * person-like clusters (0.4 m connectivity, >= 6 points, top 1.0..2.1 m, extent <= 1.0 m, height span >= 0.6 m);
  * linked scan to scan (<= 0.7 m per 0.1 s), kept if the tracklet lasts >= 2 s;
  * a tracklet inside the camera view must be confirmed by the original detections in >= 50 % of the frames where it
    is unoccluded (otherwise it is an object the camera shows not to be a person); outside the view it is kept.
Samples on the 20 Hz grid, src 'lidar', pose stand/walk from the speed. Re-running replaces earlier L people.
"""
import collections
import json
import os
import sys

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import bagio_real as bio  # noqa: E402
import refine_tracks as rt  # noqa: E402

CELL = 0.25
SCEN = [f"S0{i}" for i in range(1, 10)]
CACHE = os.path.join(D, "tracks_refined", "_static_cells.npz")


def cells(P):
    return np.unique((np.floor(P[:, 0] / CELL).astype(np.int64) + 4096) * 8192 + np.floor(P[:, 1] / CELL).astype(np.int64) + 4096)


def static_cells(scans_by_scen):
    if os.path.exists(CACHE):
        return set(np.load(CACHE)["cells"].tolist())
    votes = collections.Counter()
    for s, scans in scans_by_scen.items():
        occ = collections.Counter()
        nwin, cur, curw = 0, set(), None
        for sc in scans:
            w = sc["t"] // 1_000_000_000
            if w != curw:
                if curw is not None:
                    occ.update(cur); nwin += 1
                cur, curw = set(), w
            P = sc["pw_body"]
            if len(P):
                cur.update(cells(P).tolist())
        occ.update(cur); nwin += 1
        votes.update([k for k, c in occ.items() if c >= 0.3 * nwin])
    st = np.array([k for k, c in votes.items() if c >= 5], np.int64)
    # dilate by one cell
    i, j = st // 8192, st % 8192
    dil = np.unique(np.concatenate([(i + a) * 8192 + (j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]))
    np.savez(CACHE, cells=dil)
    return set(dil.tolist())


def clusters(P):
    """grid connectivity at 0.4 m -> list of point arrays"""
    if len(P) == 0:
        return []
    g = np.floor(P[:, :2] / 0.4).astype(np.int64)
    key = {}
    for n, (a, b) in enumerate(map(tuple, g)):
        key.setdefault((a, b), []).append(n)
    seen, out = set(), []
    for k in key:
        if k in seen:
            continue
        stack, idx = [k], []
        seen.add(k)
        while stack:
            c = stack.pop()
            idx += key[c]
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    q = (c[0] + da, c[1] + db)
                    if q in key and q not in seen:
                        seen.add(q); stack.append(q)
        out.append(P[idx])
    return out


def person_like(C, rng=10.0):
    ext = np.ptp(C[:, :2], 0).max() if len(C) else 9
    if rng < 5.0:  # near the rig the tilted MID-360 only reaches the head and shoulders
        return len(C) >= 4 and 1.2 <= C[:, 2].max() <= 2.1 and ext <= 0.8
    if len(C) < 6:
        return False
    # the tilted sensor sees only the upper body up to ~8 m (S01 near-rig person: span 0.38-0.59 m at 6.3 m)
    return 1.0 <= C[:, 2].max() <= 2.1 and ext <= 1.0 and np.ptp(C[:, 2]) >= (0.3 if rng < 8.0 else 0.6)


def extra(scen, scans, static):
    tr = json.load(open(os.path.join(D, "tracks_refined", scen + ".json"), encoding="utf-8"))
    tr["people"] = [p for p in tr["people"] if not p["id"].startswith("L")]
    tracked = []
    for p in tr["people"]:
        S = np.array([s[:3] for s in p["samples"]], float)
        tracked.append((S, p["segments"]))
    det = []  # per scan: list of (x, y, top)
    for sc in scans:
        P = sc["pw_body"]
        if len(P) == 0:
            det.append([]); continue
        P = P[~np.isin(cells(P), list(static)) if False else np.array([c not in static for c in
              ((np.floor(P[:, 0] / CELL).astype(np.int64) + 4096) * 8192 + np.floor(P[:, 1] / CELL).astype(np.int64) + 4096)])]
        t = sc["t"]
        for S, segs in tracked:
            if any(g0 - 1e8 <= t <= g1 + 1e8 for g0, g1 in segs) and len(P):
                x, y = np.interp(t, S[:, 0], S[:, 1]), np.interp(t, S[:, 0], S[:, 2])
                P = P[np.hypot(P[:, 0] - x, P[:, 1] - y) > 0.9]
        P = P[np.hypot(P[:, 0] - sc["o"][0], P[:, 1] - sc["o"][1]) < 25]
        det.append([(float(np.median(C[:, 0])), float(np.median(C[:, 1])), float(C[:, 2].max()), len(C))
                    for C in clusters(P) if person_like(C, np.hypot(np.median(C[:, 0]) - sc["o"][0], np.median(C[:, 1]) - sc["o"][1]))])
    # link
    tracks, active = [], []
    for k, sc in enumerate(scans):
        used = set()
        nxt = []
        for tk in active:
            lx, ly = tk["xy"][-1]
            dt = (sc["t"] - tk["t"][-1]) / 1e9
            best, bd = None, 0.7 * max(dt / 0.1, 1.0)
            for n, (x, y, top, cnt) in enumerate(det[k]):
                d = np.hypot(x - lx, y - ly)
                if n not in used and d < bd:
                    best, bd = n, d
            if best is not None:
                used.add(best)
                x, y, top, cnt = det[k][best]
                tk["t"].append(sc["t"]); tk["xy"].append((x, y)); tk["top"].append(top)
                tk["miss"] = 0
                nxt.append(tk)
            else:
                tk["miss"] += 1
                (nxt if tk["miss"] <= 3 else tracks).append(tk)
        for n, (x, y, top, cnt) in enumerate(det[k]):
            if n not in used:
                nxt.append(dict(t=[sc["t"]], xy=[(x, y)], top=[top], miss=0))
        active = nxt
    tracks += active
    tracks = [tk for tk in tracks if (tk["t"][-1] - tk["t"][0]) / 1e9 >= 2.0 and len(tk["t"]) >= 15]
    cev = rt.CamEvidence(tr["bag"], tr["people"])
    added = []
    for tk in tracks:
        t = np.array(tk["t"], float); XY = np.array(tk["xy"])
        H = float(np.clip(np.median(tk["top"]), 1.45, 1.9))  # measured top (+0.05 made near-rig ones show more body)
        # camera check where the person would be in view
        res = [cev.presence("L", int(tt), x, y, H) for tt, (x, y) in zip(t[::2], XY[::2])]
        tested = [r for r in res if r]
        if len(tested) >= 5 and tested.count("present") < 0.5 * len(tested):
            continue
        grid = np.arange(np.ceil(t[0] / 5e7) * 5e7, t[-1], 5e7)
        if len(grid) < 10:
            continue
        # light smoothing
        k5 = np.ones(5) / 5
        xs = np.convolve(np.pad(XY[:, 0], 2, mode="edge"), k5, "valid")
        ys = np.convolve(np.pad(XY[:, 1], 2, mode="edge"), k5, "valid")
        gx, gy = np.interp(grid, t, xs), np.interp(grid, t, ys)
        vx, vy = np.gradient(gx) / 0.05, np.gradient(gy) / 0.05
        sp = np.convolve(np.pad(np.hypot(vx, vy), 5, mode="edge"), np.ones(11) / 11, "valid")
        o = scans[0]["o"]
        hd_still = np.degrees(np.arctan2(o[1] - gy, o[0] - gx))  # standing: facing the rig
        hd = np.where(sp > 0.3, np.degrees(np.arctan2(vy, vx)), hd_still)
        hd = np.degrees(np.unwrap(np.radians(hd)))
        samples = [[int(g), float(x), float(y), float(h % 360), float(v), "walk" if v > 0.45 else "stand", "lidar"]
                   for g, x, y, h, v in zip(grid, gx, gy, hd, sp)]
        added.append(dict(samples=samples, height_m=round(H, 2), segments=[[int(grid[0]), int(grid[-1])]],
                          tested_in_view=len(tested)))
    added.sort(key=lambda a: a["samples"][0][0])
    for n, a in enumerate(added, 1):
        a["id"] = f"L{n:02d}"
        a["source"] = "extra_tracks.py (LiDAR only)"
        tr["people"].append(a)
    json.dump(tr, open(os.path.join(D, "tracks_refined", scen + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    return [(a["id"], round((a["segments"][0][0] - tr["t_start_ns"]) / 1e9, 1), round((a["segments"][0][1] - tr["t_start_ns"]) / 1e9, 1),
             [round(v, 1) for v in a["samples"][0][1:3]], a["height_m"], a["tested_in_view"]) for a in added]


if __name__ == "__main__":
    want = sys.argv[1:] or SCEN
    scans_by = {}
    for s in SCEN if not os.path.exists(CACHE) else want:
        tr = json.load(open(os.path.join(D, "tracks_refined", s + ".json"), encoding="utf-8"))
        scans_by[s] = rt.load_scans(bio.bag_dirs()[tr["bag"]])
    static = static_cells(scans_by)
    print("static cells", len(static), flush=True)
    for s in want:
        print(s, extra(s, scans_by[s], static), flush=True)
