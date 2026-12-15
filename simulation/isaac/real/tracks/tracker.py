"""Pass 2: world-frame multi-target tracker over the whole recording (camera foot points + LiDAR clusters)."""
from common import *
import pickle, time
from scipy.optimize import linear_sum_assignment
from meas import det_measure

SIG_A = 1.2  # m/s^2 process accel noise
BIG = 1e6

def bc(p, q):
    if p is None or q is None: return np.nan
    return float(np.sum(np.sqrt(p * q)))

class Track:
    _n = 0
    def __init__(self, xy, cov, t, kind):
        Track._n += 1
        self.id = Track._n
        self.x = np.array([xy[0], xy[1], 0, 0], float)
        self.P = np.diag([cov[0, 0] + 0.05, cov[1, 1] + 0.05, 1.0, 1.0])
        self.t = t; self.t_born = t; self.t_upd = t
        self.ncam = 0; self.nlid = 0
        self.last_tid = -1; self.tid_t = 0
        self.app_u = None; self.app_l = None
        self.meas = []  # (t, kind, xy, cov, ref)
        self.alive = True
    def pred(self, t):
        dt = (t - self.t) * 1e-9
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        q = SIG_A ** 2; Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        Q[np.ix_([1, 3], [1, 3])] = Q[np.ix_([0, 2], [0, 2])]
        return F @ self.x, F @ self.P @ F.T + Q
    def predict(self, t):
        if t > self.t:
            self.x, self.P = self.pred(t); self.t = t
    def maha(self, xy, R, t):
        x, P = self.pred(t) if t > self.t else (self.x, self.P)
        S = P[:2, :2] + R; d = xy - x[:2]
        return float(d @ np.linalg.solve(S, d)), float(np.linalg.norm(d))
    def update(self, xy, R, t, kind, ref):
        self.predict(t)
        S = self.P[:2, :2] + R; Kg = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + Kg @ (xy - self.x[:2]); self.P = (np.eye(4) - Kg[:, :2] @ np.eye(4)[:2]) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.t_upd = max(self.t_upd, t)
        self.meas.append((t, kind, np.array(xy), R, ref))
        if kind == 'cam': self.ncam += 1
        else: self.nlid += 1

def load_events():
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    C = pickle.load(open(os.path.join(OUT, 'cache', 'clusters.pkl'), 'rb'))
    frames = {}
    for i, r in enumerate(dets):
        m = det_measure(r)
        if m is not None:  # rig frame -> world frame at the exposure time
            m['xy_rig'] = m['xy']; m['xy'] = rig_to_world_xy(m['xy'], r['t']); m['cov'] = rig_to_world_cov(m['cov'], r['t'])
            if np.isfinite(m['face']): m['face'] = float(m['face'] + rig_pose(r['t'])[0])
        r['m'] = m; r['i'] = i
        frames.setdefault(r['t'], []).append(r)
    # frame times incl. empty frames
    for si, (d, b, p) in enumerate(scenarios()):
        for rr in read_csv(os.path.join(p, 'timestamps_color.csv')):
            frames.setdefault(int(rr['header_stamp_ns']), [])
    ev = [(t, 'cam', v) for t, v in frames.items()]
    for k, c in enumerate(C):
        for j, cl in enumerate(c['cl']): cl['ref'] = (k, j)
        ev.append(((c['t0'] + c['t1']) // 2, 'lid', c['cl']))
    ev.sort(key=lambda e: e[0])
    return dets, C, ev

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

def person_like(cl):
    return 0.6 <= cl['zmax'] <= 2.15 and cl['n'] >= 3 and cl['diam'] <= 1.6

def run():
    dets, C, ev = load_events()
    tracks = []; dead = []; tid_owner = {}
    t0 = time.time()
    for t, kind, items in ev:
        # retire
        keep = []
        for tr in tracks:
            age_ok = (t - tr.t_upd) * 1e-9
            nh = tr.ncam + tr.nlid
            lim = 0.6 if nh < 4 else 2.5
            if age_ok > lim: tr.alive = False; dead.append(tr)
            else: keep.append(tr)
        tracks = keep
        if kind == 'cam':
            D = [r for r in items if r['m'] is not None and r['conf'] >= 0.2]
            # drop duplicate boxes
            D.sort(key=lambda r: -r['conf'])
            D2 = []
            for r in D:
                if all(iou(r['box'], q['box']) < 0.7 for q in D2): D2.append(r)
            D = D2
            if not D: continue
            for r in D:
                bh = r['box'][3] - r['box'][1]
                r['clean'] = bh > 60 and r['hist_u'] is not None and r['hist_l'] is not None and all(iou(r['box'], q['box']) < 0.15 for q in D if q is not r)
            cost = np.full((len(D), len(tracks)), BIG)
            for i, r in enumerate(D):
                m = r['m']
                for j, tr in enumerate(tracks):
                    d2, de = tr.maha(m['xy'], m['cov'], t)
                    dtu = (t - tr.t_upd) * 1e-9
                    rad = np.sqrt(np.trace(m['cov']))  # camera range uncertainty
                    if d2 > 16 or de > 0.6 + 1.6 * dtu + 2 * rad: continue
                    c = d2
                    own = tid_owner.get(r['tid'])
                    if r['tid'] >= 0 and own is not None and own[0] is not tr and (t - own[1]) * 1e-9 < 1.0: c += 5.0
                    a = np.nan
                    if r['clean'] and tr.app_u is not None:
                        with np.errstate(all='ignore'):
                            a = np.nanmean([bc(r['hist_u'], tr.app_u), bc(r['hist_l'], tr.app_l)])
                    if np.isfinite(a):
                        if a < 0.62: continue
                        c += 10.0 * (1 - a)
                    if r['tid'] >= 0 and r['tid'] == tr.last_tid and (t - tr.tid_t) * 1e-9 < 1.5: c -= 3.0
                    cost[i, j] = c
            ri, ci = linear_sum_assignment(cost) if len(tracks) else (np.array([], int), np.array([], int))
            matched = set()
            for i, j in zip(ri, ci):
                if cost[i, j] >= BIG / 2: continue
                r = D[i]; tr = tracks[j]; m = r['m']
                tr.update(m['xy'], m['cov'], t, 'cam', r['i'])
                if r['tid'] >= 0: tr.last_tid = r['tid']; tr.tid_t = t; tid_owner[r['tid']] = (tr, t)
                for nm, h in (('app_u', r['hist_u']), ('app_l', r['hist_l'])):
                    if h is not None and (r['clean'] or getattr(tr, nm) is None):
                        old = getattr(tr, nm)
                        setattr(tr, nm, h.copy() if old is None else 0.9 * old + 0.1 * h)
                matched.add(i)
            for i, r in enumerate(D):
                if i in matched or r['conf'] < 0.4: continue
                if any(iou(r['box'], D[k]['box']) > 0.4 for k in matched): continue
                m = r['m']
                if any(tr.maha(m['xy'], m['cov'], t)[0] < 6 for tr in tracks): continue
                tr = Track(m['xy'], m['cov'], t, 'cam'); tr.update(m['xy'], m['cov'], t, 'cam', r['i'])
                tr.last_tid = r['tid']; tr.tid_t = t; tr.app_u = r['hist_u']; tr.app_l = r['hist_l']
                if r['tid'] >= 0: tid_owner[r['tid']] = (tr, t)
                tracks.append(tr)
        else:
            Cl = [c for c in items if person_like(c)]
            if not Cl: continue
            cost = np.full((len(Cl), len(tracks)), BIG)
            for i, c in enumerate(Cl):
                s = 0.10 + 0.15 * max(c['diam'] - 0.5, 0)
                R = np.eye(2) * s ** 2
                c['R'] = R
                for j, tr in enumerate(tracks):
                    d2, de = tr.maha(c['xy'], R, c['t'])
                    if d2 > 12 or de > 0.9: continue
                    cost[i, j] = d2
            ri, ci = linear_sum_assignment(cost) if len(tracks) else (np.array([], int), np.array([], int))
            matched = set()
            for i, j in zip(ri, ci):
                if cost[i, j] >= BIG / 2: continue
                c = Cl[i]
                # merged cluster: another track also well inside -> skip update (biased centroid)
                if np.sum(cost[i] < 9) >= 2:
                    matched.add(i); continue
                tracks[j].update(c['xy'], c['R'], c['t'], 'lid', c['ref'])
                matched.add(i)
            for i, c in enumerate(Cl):
                if i in matched: continue
                if not (0.9 <= c['zmax'] <= 2.1 and c['n'] >= 6 and c['diam'] <= 1.0): continue
                if any(np.linalg.norm(tr.pred(c['t'])[0][:2] - c['xy']) < 1.0 for tr in tracks): continue
                tr = Track(c['xy'], c['R'], c['t'], 'lid'); tr.update(c['xy'], c['R'], c['t'], 'lid', c['ref'])
                tracks.append(tr)
    dead += tracks
    print('tracks', len(dead), time.time() - t0)
    out = [dict(id=tr.id, meas=tr.meas, ncam=tr.ncam, nlid=tr.nlid, app_u=tr.app_u, app_l=tr.app_l) for tr in dead if tr.ncam + tr.nlid >= 4]
    pickle.dump(out, open(os.path.join(OUT, 'cache', 'raw_tracks.pkl'), 'wb'))
    print('kept', len(out))

if __name__ == '__main__':
    run()
