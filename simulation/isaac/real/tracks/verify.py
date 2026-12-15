"""Verification: reproject fused 20 Hz tracks into camera images and LiDAR clusters."""
from viz import *
from meas import det_measure
from scipy.optimize import linear_sum_assignment

def load_tracks():
    out = {}
    for si, (d, b, p) in enumerate(SC):
        out[si] = json.load(open(os.path.join(OUT, d[:3] + '.json'), encoding='utf-8'))
    return out

def interp_people(J, t):
    """positions of people at time t (only if t inside their sample range and sample within 0.06 s)."""
    res = []
    for pp in J['people']:
        S = pp['_arr']
        if t < S[0, 0] - 3e7 or t > S[-1, 0] + 3e7: continue
        k = np.searchsorted(S[:, 0], t)
        k0 = max(k - 1, 0); k1 = min(k, len(S) - 1)
        if min(abs(S[k0, 0] - t), abs(S[k1, 0] - t)) > 6e7: continue
        if S[k1, 0] == S[k0, 0]: xy = S[k0, 1:3]
        else:
            a = (t - S[k0, 0]) / (S[k1, 0] - S[k0, 0]); a = np.clip(a, 0, 1)
            xy = (1 - a) * S[k0, 1:3] + a * S[k1, 1:3]
        res.append((pp['id'], xy, pp))
    return res

def main(make_overlays=True):
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    C = pickle.load(open(os.path.join(OUT, 'cache', 'clusters.pkl'), 'rb'))
    TJ = load_tracks()
    for si in TJ:
        for pp in TJ[si]['people']:
            pp['_arr'] = np.array([[s[0], s[1], s[2]] for s in pp['samples']], dtype=np.float64)
    byframe = {}
    for r in dets: byframe.setdefault((r['si'], r['fi']), []).append(r)
    report = {}
    for si, (d, b, p) in enumerate(SC):
        J = TJ[si]
        cs = read_csv(os.path.join(p, 'timestamps_color.csv'))
        ndet = nmatch = 0; errs = []; errs_m = []
        for fi, rr in enumerate(cs):
            t = int(rr['header_stamp_ns'])
            D = [r for r in byframe.get((si, fi), []) if r['conf'] >= 0.4]
            if not D: continue
            P = interp_people(J, t)
            ndet += len(D)
            if not P: continue
            cost = np.full((len(D), len(P)), 1e6)
            for i, r in enumerate(D):
                m = det_measure(r)
                x1, y1, x2, y2 = r['box']; bh = y2 - y1; bw = x2 - x1
                for j, (pid, xy, pp) in enumerate(P):
                    zf = 0.07 if (m and m['meth'] == 'ankle') else 0.0
                    uv, z = project_world(np.r_[world_to_rig_xy(xy, t), zf])
                    if z[0] <= 0: continue
                    u, v = uv[0]
                    if not (x1 - 0.25 * bw <= u <= x2 + 0.25 * bw): continue
                    if m is None: continue
                    if m['meth'] in ('ankle', 'bbox'):
                        if m['meth'] == 'ankle':
                            fu, fv = r['kp'][[15, 16], 0].mean(), r['kp'][[15, 16], 1].mean()
                        else:
                            fu, fv = 0.5 * (x1 + x2), y2
                        e = np.hypot(u - fu, v - fv)
                        if e > 0.35 * bh + 15: continue
                        cost[i, j] = e
                    else:
                        # truncated person: compare in world
                        e = np.linalg.norm(rig_to_world_xy(m['xy'], t) - xy)
                        if e > 1.2: continue
                        cost[i, j] = 200 + 100 * e
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] >= 1e5: continue
                nmatch += 1
                if cost[i, j] < 200: errs.append(cost[i, j])
                m = det_measure(D[i])
                errs_m.append(np.linalg.norm(rig_to_world_xy(m['xy'], t) - P[j][1]))
        # lidar
        ld = []; nl = nlm = 0
        for c in C:
            if c['si'] != si: continue
            for cl in c['cl']:
                if not (0.9 <= cl['zmax'] <= 2.1 and cl['n'] >= 8 and cl['diam'] <= 1.0): continue
                nl += 1
                P = interp_people(J, cl['t'])
                if not P: continue
                dd = min(np.linalg.norm(xy - cl['xy']) for _, xy, _ in P)
                if dd < 1.0: ld.append(dd); nlm += 1
        rep = dict(people=len(J['people']), yolo_dets=ndet, matched=nmatch, frac_matched=round(nmatch / max(ndet, 1), 3),
                   median_foot_reproj_px=round(float(np.median(errs)), 2) if errs else None,
                   median_cam_world_err_m=round(float(np.median(errs_m)), 3) if errs_m else None,
                   lidar_person_clusters=nl, lidar_clusters_near_track=nlm,
                   median_track_lidar_dist_m=round(float(np.median(ld)), 3) if ld else None)
        report[d[:3]] = rep
        print(d[:3], rep, flush=True)
    json.dump(report, open(os.path.join(OUT, 'check', 'verification.json'), 'w'), indent=1)
    return report

if __name__ == '__main__':
    main()

def overlays(frames_per=2):
    TJ = load_tracks()
    C = pickle.load(open(os.path.join(OUT, 'cache', 'clusters.pkl'), 'rb'))
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    byframe = {}
    for r in dets: byframe.setdefault((r['si'], r['fi']), []).append(r)
    for si in TJ:
        for pp in TJ[si]['people']:
            pp['_arr'] = np.array([[s[0], s[1], s[2]] for s in pp['samples']], dtype=np.float64)
    for si, (d, b, p) in enumerate(SC):
        cs = read_csv(os.path.join(p, 'timestamps_color.csv'))
        lsc = [(k, c) for k, c in enumerate(C) if c['si'] == si]
        for q in range(frames_per):
            fi = int((q + 0.5) / frames_per * len(cs)); t = int(cs[fi]['header_stamp_ns'])
            img = imread(frame_path(si, fi))
            for r in byframe.get((si, fi), []):
                x1, y1, x2, y2 = [int(v) for v in r['box']]; cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 1)
            # lidar scan nearest in time
            k, c = min(lsc, key=lambda kc: abs((kc[1]['t0'] + kc[1]['t1']) // 2 - t))
            for cl in c['cl']:
                uv, z = project_world(cl['pts'].astype(float))
                for (u, v), zz in zip(uv, z):
                    if zz > 0 and 0 <= u < 1280 and 0 <= v < 720: cv2.circle(img, (int(u), int(v)), 1, (0, 200, 255), -1)
            P = interp_people(TJ[si], t)
            # BEV inset
            B, fm = bev_canvas(xr=(-2, 22), yr=(-12, 12), s=10)
            for pid, xy, pp in P:
                col = colour(int(pid[1:]))
                xr = world_to_rig_xy(xy, t)
                g, z = project_world(np.r_[xr, 0.0]); hd, z2 = project_world(np.r_[xr, pp['height_m']])
                if z[0] > 0:
                    u, v = g[0]
                    cv2.line(img, (int(u), int(v)), (int(hd[0, 0]), int(hd[0, 1])), col, 2)
                    cv2.circle(img, (int(u), int(v)), 6, col, 2)
                    k2 = np.searchsorted(pp['_arr'][:, 0], t); k2 = min(k2, len(pp['samples']) - 1)
                    s = pp['samples'][k2]
                    cv2.putText(img, f"{pid} {s[5]}", (int(u) - 20, int(v) + 18), 0, 0.5, col, 2)
                cv2.circle(B, fm(*xy), 4, col, -1); cv2.putText(B, pid, fm(*xy), 0, 0.35, col, 1)
            img[720 - B.shape[0]:, 1280 - B.shape[1]:] = B
            cv2.putText(img, f"{d[:3]} t={float(cs[fi]['t_from_recording_start_s']):.1f}s", (10, 30), 0, 0.9, (0, 255, 255), 2)
            imwrite(os.path.join(OUT, 'check', f'{d[:3]}_{q}.jpg'), img)
