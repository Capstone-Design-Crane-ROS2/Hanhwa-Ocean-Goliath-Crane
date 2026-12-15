"""Pass 5: build 20 Hz samples per identity and write per-scenario JSON files."""
from common import *
import pickle
from build import build_person, finalize

GID = {'A': 'P01', 'B': 'P02', 'C': 'P03', 'D': 'P04', 'E': 'P05', 'F': 'P06', 'G': 'P07', 'H': 'P08', 'I': 'P09', 'J': 'P10', 'K': 'P11', 'X1': 'P12', 'X2': 'P13'}

def scen_windows():
    out = []
    for si, (d, b, p) in enumerate(scenarios()):
        cs = read_csv(os.path.join(p, 'timestamps_color.csv')); ls = read_csv(os.path.join(p, 'timestamps_lidar.csv'))
        t0 = min(int(cs[0]['header_stamp_ns']), int(ls[0]['scan_start_ns']))
        t1 = max(int(cs[-1]['header_stamp_ns']), int(ls[-1]['last_point_ns']))
        out.append((d, b, t0, t1))
    return out

def main():
    dets = pickle.load(open(os.path.join(OUT, 'cache', 'dets.pkl'), 'rb'))
    C = pickle.load(open(os.path.join(OUT, 'cache', 'clusters.pkl'), 'rb'))
    P = pickle.load(open(os.path.join(OUT, 'cache', 'fused.pkl'), 'rb'))
    # det_measure results with identity height are needed by build (r['mw'])
    from fuse import cam_meas
    res = {}
    for nm, p in P.items():
        cam_meas(dets, p['idx'], p['H'])
        M = sorted(p['cam'] + p['lid'] + p['ext'], key=lambda m: m[0])
        ivs, samples, cues = build_person(M, dets, C)
        F = finalize(ivs, samples, cues, H=p['H'])
        res[nm] = F
        n = len(F['grid']); from collections import Counter
        print(nm, GID[nm], 'samples', n, 'intervals', len(ivs), dict(Counter(F['src'])), dict(Counter(F['pose'])), flush=True)
    pickle.dump(res, open(os.path.join(OUT, 'cache', 'final.pkl'), 'wb'))
    for d, b, t0, t1 in scen_windows():
        people = []
        for nm, F in res.items():
            m = (F['grid'] >= t0) & (F['grid'] <= t1)
            if m.sum() < 10: continue  # < 0.5 s in this scenario
            S = []
            for i in np.where(m)[0]:
                S.append([int(F['grid'][i]), round(float(F['X'][i, 0]), 3), round(float(F['X'][i, 1]), 3), round(float(F['heading'][i]), 1),
                          round(float(F['speed'][i]), 3), str(F['pose'][i]), str(F['src'][i])])
            people.append(dict(id=GID[nm], height_m=round(F['H'], 2), samples=S))
        people.sort(key=lambda p: p['id'])
        J = dict(scenario=d, bag=b, t_start_ns=t0, t_end_ns=t1, dt_s=0.05,
                 frame='world of rig_real.json (+ rig_pose.json for the moving-rig period): origin on ground under LiDAR, z up, x camera forward, y left',
                 sample_fields=['t_ns', 'x_m', 'y_m', 'heading_deg', 'speed_mps', 'pose', 'src'], people=people)
        json.dump(J, open(os.path.join(OUT, d[:3] + '.json'), 'w', encoding='utf-8'), ensure_ascii=False)
        print(d[:3], len(people), [p['id'] for p in people])

if __name__ == '__main__':
    main()
