"""Offline check of lidar_model on the existing Isaac bags: beam-by-beam agreement with the original before / after.
  ../../training/yolo/venv/Scripts/python.exe b2/lidar_eval.py [keys]"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crosscheck as cc  # noqa: E402
import lidar_model as lm  # noqa: E402
sys.path.insert(0, cc.ROOT)
import scene_lib as sl  # noqa: E402


def compare(pa, pb, wa, g, scene, t, R_=None, T_=None):
    ra, rb_ = np.linalg.norm(pa, axis=1), np.linalg.norm(pb, axis=1)
    va, vb = ra > 0.1, rb_ > 0.1
    bgm = ~lm.boxes_mask(wa, scene, t, 0.4)
    both = va & vb
    dr = np.abs(ra - rb_)
    st = lambda m: dict(med=round(float(np.median(dr[m])), 4), w20=round(float((dr[m] < 0.2).mean()), 4)) if m.any() else None
    return dict(agree=float((va == vb).mean()), bg=st(both & bgm), ground=st(both & bgm & (wa[:, 2] < 0.3)),
                struct=st(both & bgm & (wa[:, 2] >= 0.3)), near5=(int((va & (ra < 5)).sum()), int((vb & (rb_ < 5)).sum())),
                obj=st(both & ~bgm & lm.boxes_mask(wa, scene, t, 0.15)),
                objn=(int((va & lm.boxes_mask(wa, scene, t, 0.15)).sum()), int((vb & lm.boxes_mask(pb @ R_.T + T_, scene, t, 0.15)).sum())))


def run(key, n=8):
    bag = os.path.basename(glob.glob(os.path.join(cc.ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0])[:-5]
    scene = sl.load_scene(os.path.join(cc.ROOT, "scenes", bag + ".json"))
    rig = scene["rig"]
    A = cc.Bag(glob.glob(os.path.join(cc.SRC, "*", bag, "bag"))[0])
    B = cc.Bag(os.path.join(cc.ROOT, "out", bag + "_isaac"), ro=False)
    la, lb = cc.stamps(A, "/point_cloud_A", 10), cc.stamps(B, "/point_cloud_A", 10)
    ks = sorted(set(la) & set(lb))
    ks = [ks[i] for i in np.linspace(0, len(ks) - 1, n).astype(int)]
    M = lm.LidarModel(scene, rig, log=lambda *a: None)
    rows = []
    for k in ks:
        pa, ta = cc.pc_grid(A, la[k])
        pb, tb = cc.pc_grid(B, lb[k])
        tf = cc.tf_at(A, ta)["OS1_A"]
        Rm, T = sl.quat_to_mat(tf["q_xyzw"]), np.asarray(tf["t"], float)
        wa = pa @ Rm.T + T
        pm = M.apply(pb, int(round(tb * 1e9))).astype(np.float64)
        rows.append(dict(t=round(ta, 1), raw=compare(pa, pb, wa, None, scene, ta, Rm, T), model=compare(pa, pm, wa, None, scene, ta, Rm, T)))
    agg = {}
    for w in ("raw", "model"):
        agg[w] = dict(agree=round(np.mean([r[w]["agree"] for r in rows]), 4),
                      **{f"{s}_{m}": round(float(np.mean([r[w][s][m] for r in rows if r[w][s]])), 4) for s in ("bg", "ground", "struct", "obj") for m in ("med", "w20")},
                      near5=np.mean([r[w]["near5"] for r in rows], 0).round(0).tolist(),
                      objn=np.sum([r[w]["objn"] for r in rows], 0).tolist())
    print(key, bag, json.dumps(agg), flush=True)
    return agg


if __name__ == "__main__":
    for k in sys.argv[1:] or ["09", "12"]:
        run(k)
