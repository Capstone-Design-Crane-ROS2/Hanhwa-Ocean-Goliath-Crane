"""Per-beam background model of the original 2nd-release LiDAR (OS1, 3600 x 128 beam grid, static sensor pose).

For every static-sensor bag (all but S10) and every sampled revolution, beams whose return falls inside a GT box
(0.4 m margin, moving objects at the revolution's stamp) are left out; per bag and beam we keep how often the beam
was observed, how often it returned, the median range and a robust spread. lidar_model.py combines the bags
leave-one-out (the model for a bag never uses that bag), so the background a bag gets is the one measured in the
other recordings of the same site, just as the camera plate is.

  ../../training/yolo/venv/Scripts/python.exe b2/lidar_bg.py   -> b2/lidar_bg.npz
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crosscheck as cc  # noqa: E402
import rosbag_io as rb  # noqa: E402
sys.path.insert(0, cc.ROOT)
import scene_lib as sl  # noqa: E402

N_REV = int(os.environ.get("BG_REVS", 80))
OUT = os.path.join(cc.ROOT, "b2", "lidar_bg.npz")


def boxes_mask(P_world, scene, t_s, margin=0.4):
    m = np.zeros(len(P_world), bool)
    for o in scene["objects"]:
        c = np.asarray(o["box_corners_world"], float).copy()
        if o.get("motion"):
            dx, dy = sl.motion_offset(o, t_s, scene)
            c[:, 0] += dx
            c[:, 1] += dy
        ctr = c[:4, :2].mean(0)
        e0, e1 = c[1, :2] - c[0, :2], c[3, :2] - c[0, :2]
        L0, L1 = np.linalg.norm(e0), np.linalg.norm(e1)
        d = P_world[:, :2] - ctr
        a0, a1 = np.abs(d @ (e0 / L0)), np.abs(d @ (e1 / L1))
        m |= (a0 <= L0 / 2 + margin) & (a1 <= L1 / 2 + margin) & (P_world[:, 2] >= c[:, 2].min() - 0.3) & (P_world[:, 2] <= c[:, 2].max() + margin)
    return m


def main():
    bags = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(cc.ROOT, "scenes", "capstone_b2_*.json")))
    bags = [b for b in bags if not sl.load_scene(os.path.join(cc.ROOT, "scenes", b + ".json")).get("crane_motion")]
    names, VALID, RET, MED, SPR = [], [], [], [], []
    dsum = None
    floor = {}
    for bag in bags:
        scene = sl.load_scene(os.path.join(cc.ROOT, "scenes", bag + ".json"))
        A = cc.Bag(glob.glob(os.path.join(cc.SRC, "*", bag, "bag"))[0])
        rows = A.rows("/point_cloud_A")
        sel = np.linspace(0, len(rows) - 1, min(N_REV, len(rows))).astype(int)
        tf = cc.tf_at(A, 0)["OS1_A"] if "OS1_A" in cc.tf_at(A, 0) else None
        Rs, Ok = [], []
        for i in sel:
            p, t = cc.pc_grid(A, rows[i])
            if tf is None:
                tf = cc.tf_at(A, t)["OS1_A"]
            Rm, T = sl.quat_to_mat(tf["q_xyzw"]), np.asarray(tf["t"], float)
            r = np.linalg.norm(p, axis=1)
            ret = r > 0.1
            inbox = ret & boxes_mask(p @ Rm.T + T, scene, t)
            Rs.append(np.where(ret, r, 0).astype(np.float32))
            Ok.append(~inbox)
            u = np.where(ret[:, None], p / np.maximum(r, 1e-6)[:, None], 0)
            dsum = u if dsum is None else dsum + u
        R, OK = np.stack(Rs), np.stack(Ok)
        ret = (R > 0.1) & OK
        Rn = np.where(ret, R, np.nan)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore")
            med = np.nanmedian(Rn, 0)
            spr = 1.4826 * np.nanmedian(np.abs(Rn - med), 0)
        names.append(bag)
        VALID.append(OK.sum(0).astype(np.int16))
        RET.append(ret.sum(0).astype(np.int16))
        MED.append(np.nan_to_num(med).astype(np.float32))
        SPR.append(np.nan_to_num(spr).astype(np.float32))
        # original-vs-original floor: consecutive sampled revolutions, background beams only
        a, b = R[:-1], R[1:]
        m = OK[:-1] & OK[1:]
        va, vb = a > 0.1, b > 0.1
        both = va & vb & m
        dr = np.abs(a - b)[both]
        floor[bag] = dict(return_agree=round(float((va == vb)[m].mean()), 4), median_m=round(float(np.median(dr)), 4),
                          within_5cm=round(float((dr < 0.05).mean()), 4), within_20cm=round(float((dr < 0.2).mean()), 4))
        print(bag, len(sel), "revs; floor", floor[bag], flush=True)
    d = dsum / np.maximum(np.linalg.norm(dsum, axis=1, keepdims=True), 1e-9)
    np.savez_compressed(OUT, bags=np.array(names), valid=np.stack(VALID), ret=np.stack(RET), med=np.stack(MED), spr=np.stack(SPR),
                        dirs=d.astype(np.float32))
    json.dump(floor, open(os.path.join(cc.ROOT, "out", "compare_b2", "lidar_floor.json"), "w"), indent=1)
    print("wrote", OUT, os.path.getsize(OUT) // 1024 // 1024, "MB")


if __name__ == "__main__":
    main()
