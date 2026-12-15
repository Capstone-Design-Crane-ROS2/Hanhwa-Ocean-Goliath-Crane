"""Cross-check every Isaac 2nd-release bag against its original, message by message.

  capstone_yolo\\venv\\Scripts\\python.exe b2\\crosscheck.py [01 04 ...]

Per scenario (originals opened read-only):
  1. topics / types / counts, camera stamps present in one bag only
  2. GT at every common camera stamp: positions, yaw, box corners, state, LiDAR stamps, scene_info
  3. camera images at sampled common stamps: PSNR, SSIM, colour shift, global pixel offset (phase correlation),
     split into GT-object boxes and background
  4. LiDAR at sampled common revolutions: beam-by-beam range agreement (both bags store the same 460800 beam
     grid), split into GT-object points and background
  5. reference mp4 vs original bag /rgb (is the mp4 the bag?)
Writes out/compare_b2/crosscheck/<bag>.json, a diff picture of the worst frame and crosscheck_summary.json.
"""
import glob, json, os, sqlite3, sys
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import rosbag_io as rb, scene_lib as sl  # noqa: E402
# paths: folders of this repository unless set in the environment (see README)
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))

SRC = _BAGS_2ND
OUT = os.path.join(ROOT, "out", "compare_b2", "crosscheck")
os.makedirs(OUT, exist_ok=True)
N_IMG, N_PC = 40, 15


class Bag:
    def __init__(self, d, ro=True):
        uri = "file:" + os.path.join(d, "bag_0.db3").replace("\\", "/") + ("?mode=ro&immutable=1" if ro else "")
        self.c = sqlite3.connect(uri, uri=True)
        self.topics = {n: (i, t) for i, n, t in self.c.execute("select id,name,type from topics")}

    def count(self, topic):
        return self.c.execute("select count(*) from messages where topic_id=?", (self.topics[topic][0],)).fetchone()[0] if topic in self.topics else 0

    def rows(self, topic):
        if topic not in self.topics:
            return []
        return [r for (r,) in self.c.execute("select id from messages where topic_id=? order by timestamp", (self.topics[topic][0],))]

    def data(self, rowid):
        return bytes(self.c.execute("select data from messages where id=?", (rowid,)).fetchone()[0])

    def all(self, topic):
        if topic not in self.topics:
            return []
        return [bytes(b) for (b,) in self.c.execute("select data from messages where topic_id=? order by timestamp", (self.topics[topic][0],))]


def header_stamp(b):
    r = rb._R(b)
    t, _ = r.header()
    return t


def stamps(bag, topic, rate):
    """{round(stamp*rate): rowid} from the message headers (images are read one at a time)."""
    out = {}
    for rid in bag.rows(topic):
        b = bag.c.execute("select substr(data,1,64) from messages where id=?", (rid,)).fetchone()[0]
        out[int(round(header_stamp(bytes(b)) * rate))] = rid
    return out


_tfcache = {}


def tf_at(bag, t_s):
    """Sensor poses: /tf_static, or the /tf message nearest to t_s (S10: the crane drives)."""
    if bag.count("/tf_static"):
        return {t["child"]: t for t in rb.read_tf(bag.all("/tf_static")[0])}
    if id(bag) not in _tfcache:
        msgs = bag.all("/tf")
        sts = []
        for b in msgs:
            r = rb._R(b)
            r.u32()
            s_, _ = r.header()
            sts.append(s_)
        _tfcache[id(bag)] = (np.array(sts), msgs)
    sts, msgs = _tfcache[id(bag)]
    return {t["child"]: t for t in rb.read_tf(msgs[int(np.argmin(np.abs(sts - t_s)))])}


def project(P, tf, K):
    R, T = sl.quat_to_mat(tf["q_xyzw"]), np.asarray(tf["t"], float)
    pc = (np.asarray(P, float) - T) @ R
    z = -pc[:, 2]
    u = K[0] * pc[:, 0] / z + K[2]
    v = -K[4] * pc[:, 1] / z + K[5]
    return u, v, z


def image(bag, rid):
    m = rb.read_image(bag.data(rid))
    a = np.frombuffer(m["data"], np.uint8).reshape(m["h"], m["w"], -1)[:, :, :3]
    return a if m["enc"].startswith("rgb") else a[:, :, ::-1]


def ssim_map(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return ((2 * ma * mb + C1) * (2 * cab + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2))


def psnr(a, b, m=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = d[m].mean() if m is not None else d.mean()
    return float(10 * np.log10(255 ** 2 / max(mse, 1e-9)))


CORNERS = {}  # object_id -> scene-file corners, for GT messages that leave them out


def corners(o):
    return o.get("box_corners_world") or CORNERS[o["object_id"]]


def box_mask(gt, tf, K, shape, pad=6):
    m = np.zeros(shape[:2], bool)
    for o in gt["objects"]:
        u, v, z = project(corners(o), tf, K)
        if (z <= 0.3).any():
            continue
        x0, x1 = int(max(u.min() - pad, 0)), int(min(u.max() + pad, shape[1]))
        y0, y1 = int(max(v.min() - pad, 0)), int(min(v.max() + pad, shape[0]))
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
    return m


def pc_grid(bag, rid):
    m = rb.read_pc2(bag.data(rid))
    a = np.frombuffer(m["data"], np.float32).reshape(-1, m["point_step"] // 4)[:, :3].astype(np.float64)
    a[~np.isfinite(a).all(1)] = 0
    return a, m["t"]


def in_boxes(P, gt, margin=0.15):
    ins = np.zeros(len(P), bool)
    for o in gt["objects"]:
        c = np.asarray(corners(o), float)
        ctr = c[:4, :2].mean(0)
        e0, e1 = c[1, :2] - c[0, :2], c[3, :2] - c[0, :2]
        L0, L1 = np.linalg.norm(e0), np.linalg.norm(e1)
        d = P[:, :2] - ctr
        a0, a1 = np.abs(d @ (e0 / L0)), np.abs(d @ (e1 / L1))
        ins |= (a0 <= L0 / 2 + margin) & (a1 <= L1 / 2 + margin) & (P[:, 2] >= c[:, 2].min() - 0.05) & (P[:, 2] <= c[:, 2].max() + margin)
    return ins


def check(bag_name):
    od = glob.glob(os.path.join(SRC, "*", bag_name, "bag"))[0]
    nd = os.path.join(ROOT, "out", bag_name + "_isaac")
    A, B = Bag(od), Bag(nd, ro=False)
    sc = json.load(open(os.path.join(ROOT, "scenes", bag_name + ".json"), encoding="utf-8"))
    CORNERS.clear()
    CORNERS.update({g["object_id"]: g["box_corners_world"] for g in sc["objects"]})
    rep = dict(bag=bag_name)
    # 1. topics
    tops = sorted(set(A.topics) | set(B.topics))
    rep["topics"] = {t: dict(orig=A.count(t), isaac=B.count(t), type_orig=A.topics.get(t, (0, None))[1],
                             type_isaac=B.topics.get(t, (0, None))[1]) for t in tops}
    ca, cb = stamps(A, "/rgb", 30), stamps(B, "/rgb", 30)
    common = sorted(set(ca) & set(cb))
    rep["camera"] = dict(orig=len(ca), isaac=len(cb), common=len(common), only_orig=sorted(set(ca) - set(cb)),
                         only_isaac=sorted(set(cb) - set(ca)), first=[min(ca) / 30, min(cb) / 30], last=[max(ca) / 30, max(cb) / 30])
    la, lb = stamps(A, "/point_cloud_A", 10), stamps(B, "/point_cloud_A", 10)
    lcommon = sorted(set(la) & set(lb))
    rep["lidar"] = dict(orig=len(la), isaac=len(lb), common=len(lcommon), only_orig=sorted(set(la) - set(lb)), only_isaac=sorted(set(lb) - set(la)))
    # 2. GT
    ga = {g["camera_stamp_ns"]: g for g in (json.loads(rb.read_string(b)) for b in A.all("/eval/ground_truth"))}
    gb = {g["camera_stamp_ns"]: g for g in (json.loads(rb.read_string(b)) for b in B.all("/eval/ground_truth"))}
    gc = sorted(set(ga) & set(gb))
    dpos, dyaw, dcor, state_mis, lst_mis, keys_mis = 0.0, 0.0, 0.0, 0, 0, set()
    for t in gc:
        a, b = ga[t], gb[t]
        keys_mis |= set(a) ^ set(b)
        state_mis += a.get("measurement_state") != b.get("measurement_state")
        lst_mis += a.get("lidar_stamps_ns") != b.get("lidar_stamps_ns")
        ob = {o["object_id"]: o for o in b["objects"]}
        for o in a["objects"]:
            p = ob.get(o["object_id"])
            if p is None:
                dpos = float("inf")
                continue
            keys_mis |= set(o) ^ set(p)
            dpos = max(dpos, float(np.hypot(o["ground_truth"]["x"] - p["ground_truth"]["x"], o["ground_truth"]["y"] - p["ground_truth"]["y"])))
            dyaw = max(dyaw, abs((o["yaw_deg"] - p["yaw_deg"] + 180) % 360 - 180))
            if "box_corners_world" in o and "box_corners_world" in p:
                dcor = max(dcor, float(np.abs(np.asarray(o["box_corners_world"]) - np.asarray(p["box_corners_world"])).max()))
    sa = json.loads(rb.read_string(A.all("/eval/scene_info")[0])) if A.count("/eval/scene_info") else {}
    sb = json.loads(rb.read_string(B.all("/eval/scene_info")[0])) if B.count("/eval/scene_info") else {}
    diff_si = sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k))
    rep["gt"] = dict(orig=len(ga), isaac=len(gb), common=len(gc), max_pos_err_m=round(dpos, 4), max_yaw_err_deg=round(dyaw, 3),
                     max_corner_err_m=round(dcor, 4), state_mismatch=state_mis, lidar_stamp_mismatch=lst_mis,
                     key_mismatch=sorted(keys_mis), scene_info_diff_keys=diff_si)
    # 2b. small topics message by message: record time, byte equality, tf pose difference
    rec = {}
    for t in ("/camera_info", "/clock", "/tf_static", "/tf", "/eval/scene_info", "/eval/ground_truth", "/rgb", "/point_cloud_A"):
        qa = [r for r in A.c.execute("select timestamp from messages where topic_id=? order by timestamp", (A.topics[t][0],))] if t in A.topics else []
        qb = [r for r in B.c.execute("select timestamp from messages where topic_id=? order by timestamp", (B.topics[t][0],))] if t in B.topics else []
        rec[t] = dict(n=[len(qa), len(qb)], record_time_equal=qa == qb)
        if t in ("/camera_info", "/clock", "/tf_static", "/tf", "/eval/scene_info", "/eval/ground_truth"):
            da, db = A.all(t), B.all(t)
            rec[t]["bytes_equal"] = sum(x == y for x, y in zip(da, db))
            if t in ("/tf", "/tf_static") and da:
                dt = dq = 0.0
                for x, y in zip(da, db):
                    tx = {q["child"]: q for q in rb.read_tf(x)}
                    ty = {q["child"]: q for q in rb.read_tf(y)}
                    for ch in tx:
                        dt = max(dt, float(np.abs(np.subtract(tx[ch]["t"], ty[ch]["t"])).max()))
                        dq = max(dq, float(np.abs(np.subtract(tx[ch]["q_xyzw"], ty[ch]["q_xyzw"])).max()))
                rec[t].update(max_dt_m=dt, max_dq=dq)
    order_a = [r[0] for r in A.c.execute("select topic_id from messages order by timestamp, id")]
    order_b = [r[0] for r in B.c.execute("select topic_id from messages order by timestamp, id")]
    ida = {i: n for n, (i, _) in A.topics.items()}
    idb = {i: n for n, (i, _) in B.topics.items()}
    rep["messages"] = dict(per_topic=rec, same_topic_order=[ida[x] for x in order_a] == [idb[x] for x in order_b],
                           topic_table_equal=sorted((n, i, t) for n, (i, t) in A.topics.items()) == sorted((n, i, t) for n, (i, t) in B.topics.items()),
                           metadata_equal=open(os.path.join(od, "metadata.yaml"), "rb").read() == open(os.path.join(nd, "metadata.yaml"), "rb").read())
    # 3. images
    K = list(rb.read_caminfo(A.all("/camera_info")[0])["K"])
    sel = [common[i] for i in np.linspace(0, len(common) - 1, min(N_IMG, len(common))).astype(int)]
    rows, worst = [], None
    for k in sel:
        ia, ib = image(A, ca[k]), image(B, cb[k])
        g = ga.get(int(round(k / 30 * 1e9))) or ga[min(ga, key=lambda t: abs(t - k / 30 * 1e9))]
        tf = tf_at(A, k / 30)["camera_A"]
        m = box_mask(g, tf, K, ia.shape)
        gra, grb = cv2.cvtColor(ia, cv2.COLOR_RGB2GRAY), cv2.cvtColor(ib, cv2.COLOR_RGB2GRAY)
        s = ssim_map(gra, grb)
        shift = cv2.phaseCorrelate(np.float32(gra), np.float32(grb))[0]
        r = dict(t=k / 30, psnr=psnr(ia, ib), ssim=float(s.mean()),
                 psnr_bg=psnr(ia, ib, ~m), ssim_bg=float(s[~m].mean()),
                 psnr_obj=psnr(ia, ib, m) if m.any() else None, ssim_obj=float(s[m].mean()) if m.any() else None,
                 obj_px=int(m.sum()), mean_rgb_orig=ia.reshape(-1, 3).mean(0).round(2).tolist(),
                 mean_rgb_isaac=ib.reshape(-1, 3).mean(0).round(2).tolist(), shift_px=[round(shift[0], 2), round(shift[1], 2)])
        rows.append(r)
        if worst is None or r["ssim"] < worst[0]:
            worst = (r["ssim"], ia, ib)
    if worst:
        ia, ib = worst[1], worst[2]
        d = np.abs(ia.astype(int) - ib.astype(int)).mean(-1)
        heat = cv2.applyColorMap(np.clip(d * 3, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
        pic = np.concatenate([np.concatenate([ia, ib], 1), np.concatenate([heat, (0.5 * ia + 0.5 * ib).astype(np.uint8)], 1)], 0)
        cv2.imwrite(os.path.join(OUT, bag_name + "_worst.jpg"), cv2.resize(pic, (1920, 1080))[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    agg = lambda key: (round(float(np.mean([r[key] for r in rows if r[key] is not None])), 3) if any(r[key] is not None for r in rows) else None)
    rep["image"] = dict(n=len(rows), psnr=agg("psnr"), ssim=agg("ssim"), psnr_bg=agg("psnr_bg"), ssim_bg=agg("ssim_bg"),
                        psnr_obj=agg("psnr_obj"), ssim_obj=agg("ssim_obj"),
                        max_shift_px=round(float(max(max(abs(r["shift_px"][0]), abs(r["shift_px"][1])) for r in rows)), 2) if rows else None,
                        mean_rgb_orig=np.mean([r["mean_rgb_orig"] for r in rows], 0).round(1).tolist(),
                        mean_rgb_isaac=np.mean([r["mean_rgb_isaac"] for r in rows], 0).round(1).tolist(), frames=rows)
    # 4. LiDAR beam grid
    sel = [lcommon[i] for i in np.linspace(0, len(lcommon) - 1, min(N_PC, len(lcommon))).astype(int)]
    prow = []
    for k in sel:
        pa, ta = pc_grid(A, la[k])
        pb, _ = pc_grid(B, lb[k])
        if len(pa) != len(pb):
            prow.append(dict(t=k / 10, error=f"size {len(pa)} vs {len(pb)}"))
            continue
        ra, rb_ = np.linalg.norm(pa, axis=1), np.linalg.norm(pb, axis=1)
        va, vb = ra > 0.1, rb_ > 0.1
        tf = tf_at(A, ta)["OS1_A"]
        Rm, T = sl.quat_to_mat(tf["q_xyzw"]), np.asarray(tf["t"], float)
        g = min(ga.values(), key=lambda x: min(abs(s - ta * 1e9) for s in (x.get("lidar_stamps_ns") or [x["camera_stamp_ns"]])))
        wa = pa @ Rm.T + T
        obj = in_boxes(wa, g) & va
        both = va & vb
        dr = np.abs(ra - rb_)

        def stats(mask):
            if not mask.any():
                return None
            x = dr[mask]
            return dict(n=int(mask.sum()), median_m=round(float(np.median(x)), 4), p90_m=round(float(np.percentile(x, 90)), 3),
                        within_5cm=round(float((x < 0.05).mean()), 4), within_20cm=round(float((x < 0.2).mean()), 4))
        prow.append(dict(t=k / 10, returns_orig=int(va.sum()), returns_isaac=int(vb.sum()),
                         return_agree=round(float((va == vb).mean()), 4), both=int(both.sum()),
                         bg=stats(both & ~in_boxes(wa, g, 0.4)), obj=stats(both & obj),
                         bg_ground=stats(both & ~in_boxes(wa, g, 0.4) & (wa[:, 2] < 0.3)), bg_struct=stats(both & ~in_boxes(wa, g, 0.4) & (wa[:, 2] >= 0.3)),
                         obj_points_orig=int(obj.sum()), obj_points_isaac=int((in_boxes(pb @ Rm.T + T, g) & vb).sum())))
    ok = [r for r in prow if "error" not in r]
    def lagg(path):
        v = [r[path[0]][path[1]] for r in ok if r.get(path[0])]
        return round(float(np.mean(v)), 4) if v else None
    rep["lidar_beams"] = dict(n=len(ok), return_agree=round(float(np.mean([r["return_agree"] for r in ok])), 4) if ok else None,
                              bg_median_m=lagg(("bg", "median_m")), ground_median_m=lagg(("bg_ground", "median_m")), ground_within_20cm=lagg(("bg_ground", "within_20cm")),
                              struct_median_m=lagg(("bg_struct", "median_m")), struct_within_20cm=lagg(("bg_struct", "within_20cm")), bg_within_5cm=lagg(("bg", "within_5cm")), bg_within_20cm=lagg(("bg", "within_20cm")),
                              obj_median_m=lagg(("obj", "median_m")), obj_within_20cm=lagg(("obj", "within_20cm")),
                              obj_points_ratio=round(float(np.sum([r["obj_points_isaac"] for r in ok]) / max(np.sum([r["obj_points_orig"] for r in ok]), 1)), 3) if ok else None,
                              revs=prow)
    # 5. reference mp4 vs original bag
    tag = bag_name.split("_")[2]
    vid = {"01": "1_S01", "02": "2_S02", "03": "3_S03", "04": "4_S04", "06": "5_S05", "07": "6_S06", "08": "7_S07", "09": "8_S08", "10": "9_S09", "12": "10_S10"}[tag]
    mp4 = glob.glob(os.path.join(SRC, "*mp4*", vid + "_*.mp4"))
    if mp4:
        cap = cv2.VideoCapture(mp4[0])
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        keys = sorted(ca)
        ps = []
        for i in np.linspace(0, min(n, len(keys)) - 1, 8).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            okf, fr = cap.read()
            if not okf:
                continue
            fr = fr[:, :, ::-1]  # the reference mp4 is 960x540: compare against the bag frame scaled the same way
            sz = (fr.shape[1], fr.shape[0])
            best = max(psnr(fr, cv2.resize(image(A, ca[keys[j]]), sz, interpolation=cv2.INTER_AREA)) for j in range(max(0, i - 2), min(len(keys), i + 3)))
            ps.append(round(best, 2))
        rep["mp4"] = dict(file=os.path.basename(mp4[0]), frames=n, fps=round(fps, 3), size=[w, h], bag_rgb=len(ca),
                          duration_s=round(n / fps, 2) if fps else None, bag_duration_s=round((max(ca) - min(ca)) / 30 + 1 / 30, 2),
                          psnr_vs_bag_frame=ps)
    json.dump(rep, open(os.path.join(OUT, bag_name + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    s = {k: v for k, v in rep.items() if k not in ("image", "lidar_beams")}
    s["image"] = {k: v for k, v in rep["image"].items() if k != "frames"}
    s["lidar_beams"] = {k: v for k, v in rep["lidar_beams"].items() if k != "revs"}
    return s


if __name__ == "__main__":
    keys = sys.argv[1:] or ["01", "02", "03", "04", "06", "07", "08", "09", "10", "12"]
    summ = {}
    p = os.path.join(OUT, "crosscheck_summary.json")
    if os.path.exists(p):
        summ = json.load(open(p, encoding="utf-8"))
    for k in keys:
        sc = glob.glob(os.path.join(ROOT, "scenes", f"capstone_b2_{k}_*.json"))[0]
        bag = os.path.basename(sc)[:-5]
        s = check(bag)
        summ[k] = s
        print(k, json.dumps({x: s[x] for x in ("camera", "lidar", "gt", "messages", "image", "lidar_beams")}, ensure_ascii=False)[:3000], flush=True)
        json.dump(summ, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
