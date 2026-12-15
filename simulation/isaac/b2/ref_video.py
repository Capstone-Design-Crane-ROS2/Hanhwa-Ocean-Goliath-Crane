"""Reference-style camera video (960x540, black header with bag / state / index / stamp, GT boxes as projected 3D
wireframes: grey while STABILIZING, green while MEASURING) from any 2nd-release bag, in the same format as the
release's 참고용_카메라_동영상(mp4). Lets the Isaac bags be compared with those videos frame for frame.

  capstone_yolo\\venv\\Scripts\\python.exe b2\\ref_video.py fit            # fit drawing parameters on the originals
  capstone_yolo\\venv\\Scripts\\python.exe b2\\ref_video.py [keys]         # write out/compare_b2/ref_style/<n>_Sxx_isaac.mp4
"""
import glob, itertools, json, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crosscheck as cc  # noqa: E402
import rosbag_io as rb  # noqa: E402

OUT = os.path.join(cc.ROOT, "out", "compare_b2", "ref_style")
PAR_P = os.path.join(cc.ROOT, "b2", "ref_video_params.json")
VID = {"01": "1_S01", "02": "2_S02", "03": "3_S03", "04": "4_S04", "06": "5_S05", "07": "6_S06", "08": "7_S07", "09": "8_S08", "10": "9_S09", "12": "10_S10"}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
DEF = dict(hh=22, fs=0.5, ft=1, tx=4, ty=16, lw=1, col_meas=[0, 255, 0], col_stab=[200, 200, 200], lfs=0.4, ldy=3, aa=1, sep="  ")


def draw(img, g, tf, K, bag, P):
    im = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
    aa = cv2.LINE_AA if P["aa"] else cv2.LINE_8
    meas = g["measurement_state"] == "MEASURING"
    col = tuple(P["col_meas"] if meas else P["col_stab"])
    for o in g["objects"]:
        u, v, z = cc.project(cc.corners(o), tf, K)
        if (z <= 0.3).any():
            continue
        pts = np.stack([u / 2, v / 2], 1)
        for a, b in EDGES:
            cv2.line(im, tuple(np.round(pts[a]).astype(int)), tuple(np.round(pts[b]).astype(int)), col, P["lw"], aa)
        cv2.putText(im, o["object_class"], (int(round(pts[:, 0].min())), int(round(pts[:, 1].min())) - P["ldy"]),
                    P.get("lfont", 0), P["lfs"], col, P.get("lft", 1), aa)
    cv2.rectangle(im, (0, 0), (959, P["hh"] - 1), (0, 0, 0), -1)
    s = P["sep"]
    txt = f"{bag}{s}{g['measurement_state']} {g['measurement_frame_index']}{s}t={g['camera_stamp_ns'] * 1e-9:.3f}"
    cv2.putText(im, txt, (P["tx"], P["ty"]), P.get("font", 0), P["fs"], (255, 255, 255), P["ft"], aa)
    return im


def load(key, isaac=False):
    bag = os.path.basename(glob.glob(os.path.join(cc.ROOT, "scenes", f"capstone_b2_{key}_*.json"))[0])[:-5]
    A = cc.Bag(glob.glob(os.path.join(cc.SRC, "*", bag, "bag"))[0])
    B = cc.Bag(os.path.join(cc.ROOT, "out", bag + "_isaac"), ro=False) if isaac else A
    sc = json.load(open(os.path.join(cc.ROOT, "scenes", bag + ".json"), encoding="utf-8"))
    cc.CORNERS.update({o["object_id"]: o["box_corners_world"] for o in sc["objects"]})  # object ids are unique per bag
    K = list(rb.read_caminfo(A.all("/camera_info")[0])["K"])
    ga = {round(g["camera_stamp_ns"] * 30 / 1e9): g for g in (json.loads(rb.read_string(b)) for b in B.all("/eval/ground_truth"))
          if g["measurement_state"] != "FINISHED"}
    cs = cc.stamps(B, "/rgb", 30)
    return bag, A, B, K, ga, cs


def frame(key, i, isaac, P, cache={}):
    if (key, isaac) not in cache:
        cache[(key, isaac)] = load(key, isaac)
    bag, A, B, K, ga, cs = cache[(key, isaac)]
    k = sorted(cs)[i]
    return draw(cc.image(B, cs[k]), ga[k], cc.tf_at(A, k / 30)["camera_A"], K, bag, P)


def ref(key, i):
    cap = cv2.VideoCapture(glob.glob(os.path.join(cc.SRC, "*mp4*", VID[key] + "_*.mp4"))[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, fr = cap.read()
    return fr[:, :, ::-1]


def score(P, samples):
    e = []
    for key, i, R in samples:
        e.append(((frame(key, i, False, P).astype(float) - R.astype(float)) ** 2).mean())
    return 10 * np.log10(255 ** 2 / np.mean(e))


def fit():
    samples = [(k, i, ref(k, i)) for k, i in (("01", 5), ("01", 80), ("09", 300), ("04", 400), ("12", 400))]
    P = dict(DEF)
    print("start", round(score(P, samples), 3))
    P = json.load(open(PAR_P)) if os.path.exists(PAR_P) else P
    grid = dict(font=[0, 1, 2, 3, 4, 6, 7], fs=[0.4, 0.425, 0.45, 0.475, 0.5, 0.525, 0.55, 0.6, 0.65], ft=[1, 2], tx=[2, 3, 4, 5, 6, 7, 8, 10],
                ty=[14, 15, 16, 17, 18, 19], hh=[20, 21, 22, 23, 24, 25, 26], lfont=[0, 1, 2, 3, 4], lft=[1, 2],
                lw=[1, 2], lfs=[0.35, 0.4, 0.45, 0.5], ldy=[2, 3, 4, 5, 6], aa=[0, 1], sep=[" ", "  ", "   "],
                col_meas=[[0, 255, 0], [0, 220, 0], [40, 255, 40]], col_stab=[[180, 180, 180], [200, 200, 200], [220, 220, 220], [160, 160, 160]])
    for _ in range(2):  # coordinate descent
        for k, vals in grid.items():
            best = max(vals, key=lambda v: score({**P, k: v}, samples))
            P[k] = best
            print(k, best, round(score(P, samples), 3), flush=True)
    json.dump(P, open(PAR_P, "w"), indent=1)
    return P


def write(key, P):
    os.makedirs(OUT, exist_ok=True)
    bag, A, B, K, ga, cs = load(key, True)
    _, _, _, _, ga_o, ca = load(key, False)
    path = os.path.join(OUT, f"{VID[key]}_isaac.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (960, 540))
    ps = []
    cap = cv2.VideoCapture(glob.glob(os.path.join(cc.SRC, "*mp4*", VID[key] + "_*.mp4"))[0])
    for n, k in enumerate(sorted(cs)):
        im = draw(cc.image(B, cs[k]), ga[k], cc.tf_at(A, k / 30)["camera_A"], K, bag, P)
        w.write(im[:, :, ::-1].copy())
        ok, fr = cap.read()
        if ok and n % 15 == 0:  # camera area only (the header font is not the original's)
            o_im = draw(cc.image(A, ca[k]), ga_o[k], cc.tf_at(A, k / 30)["camera_A"], K, bag, P)
            ps.append((cc.psnr(im[P["hh"]:], fr[P["hh"]:, :, ::-1]), cc.psnr(o_im[P["hh"]:], fr[P["hh"]:, :, ::-1])))
    w.release()
    ps = np.array(ps)
    return path, len(cs), round(float(ps[:, 0].mean()), 2), round(float(ps[:, 1].mean()), 2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["fit"]:
        P = fit()
        for key in ("01", "09"):
            print(key, "original bag drawn in this style vs reference mp4: PSNR",
                  round(score(P, [(key, i, ref(key, i)) for i in (10, 60, 110)]), 2))
    else:
        P = json.load(open(PAR_P)) if os.path.exists(PAR_P) else DEF
        for key in sys.argv[1:] or list(VID):
            print(key, *write(key, P), "(path, frames, PSNR vs reference mp4 below the header: Isaac, original bag drawn the same way)", flush=True)
