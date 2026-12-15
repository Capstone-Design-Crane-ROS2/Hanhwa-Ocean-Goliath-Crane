"""Builds gen_lidar.py from the YOLO generator so layouts, weather and rig draws stay identical (same random sequence).
Changes: LiDAR always on, no JPEG, output under training/lidar/data, meta lists every placed object (also unlabeled ones)."""
import os

# paths: folders of this repository unless set in the environment (see README)
_YOLO_DIR = os.environ.get("CAPSTONE_YOLO", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "training", "yolo")))
_LIDAR_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
src = open(os.path.join(_YOLO_DIR, "gen_synth.py"), encoding="utf-8").read()
R = [
    ('HERE = os.path.dirname(os.path.abspath(__file__))',
     'HERE = os.environ.get("CAPSTONE_YOLO", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "yolo")))  # common.py lives there\n'
     'LROOT = os.path.dirname(os.path.abspath(__file__))'),
    ('lidar_ann, lidar_prim = None, None\nif a.vary:\n', 'lidar_ann, lidar_prim = None, None\nif True:  # LiDAR for every image\n'),
    ('OUT = os.path.join(HERE, "dataset", a.dataset, a.split)', 'OUT = os.path.join(LROOT, "data", a.dataset, a.split)'),
    ('for sub in ("images", "labels") + (("lidar", "meta") if a.vary else ()):', 'for sub in ("labels", "lidar", "meta"):'),
    ('    Image.fromarray(rgb).save(f"{OUT}/images/{name}.jpg", quality=92)\n', '    # image not saved: the YOLO run already has it (same seed, same layout)\n'),
    ('keep_objs.append(dict(cls=it["cls"], x=x, y=y, yaw=yaw, box=list(map(float, b)), corners=cw.tolist()))',
     'keep_objs.append(dict(cls=it["cls"], x=x, y=y, yaw=yaw, box=list(map(float, b)), corners=cw.tolist(), path=it["path"]))'),
    ('''    if a.vary:
        for c_, b_ in background_boxes(cam, margin=1.0):
            if c_ in CID:
                lines.append(yolo_line(CID[c_], b_))
        arr = lidar_ann.get_data()
        arr = arr.get("data") if isinstance(arr, dict) else arr
        P = np.asarray(arr, np.float32).reshape(-1, 3)
        P = P[(P * P).sum(1) > 1e-4]
        np.savez(f"{OUT}/lidar/{name}.npz", p=np.clip(np.round(P * 100), -32767, 32767).astype(np.int16))  # centimetres, LiDAR frame
        json.dump(dict(weather=weather, hour=hour, rig=rig_now, objects=keep_objs), open(f"{OUT}/meta/{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
''', '''    if a.vary:
        for c_, b_ in background_boxes(cam, margin=1.0):
            if c_ in CID:
                lines.append(yolo_line(CID[c_], b_))
    arr = lidar_ann.get_data()
    arr = arr.get("data") if isinstance(arr, dict) else arr
    P = np.asarray(arr, np.float32).reshape(-1, 3)
    P = P[(P * P).sum(1) > 1e-4]
    np.savez(f"{OUT}/lidar/{name}.npz", p=np.clip(np.round(P * 100), -32767, 32767).astype(np.int16))  # centimetres, LiDAR frame
    shown = {o["path"] for o in keep_objs}
    all_objs = [dict(cls=it["cls"], path=it["path"], x=x, y=y, yaw=yaw, corners=corners_world(it, x, y, yaw).tolist(), labelled=it["path"] in shown)
                for it, x, y, yaw in current]
    rig_full = rig_now if a.vary else dict(rig_now, cam_t=list(C["t"]), cam_q=list(C["q_xyzw"]), K=list(C["K"]), lidar_t=list(L["t"]), lidar_q=list(L["q_xyzw"]))
    json.dump(dict(weather=weather, hour=hour, rig=rig_full, objects=keep_objs, all_objects=all_objs), open(f"{OUT}/meta/{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
'''),
]
R.append(('a = ap.parse_args()\n', 'a = ap.parse_args()\n' + 'import os as _os, sys as _sys\nif _os.path.exists(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "STOP_GPU")):  # GPU handed to another job: start nothing\n    print("STOPPED_BY_FILE", flush=True)\n    _sys.exit(3)\n'))
for old, new in R:
    assert src.count(old) == 1, old[:60]
    src = src.replace(old, new)
open(os.path.join(_LIDAR_DIR, "gen_lidar.py"), "w", encoding="utf-8").write(src)
print("ok")
