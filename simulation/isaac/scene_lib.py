"""Scene description + recording protocol shared by the Isaac Sim runner and the numpy preview.

Nothing in here imports Isaac Sim, so it can be tested with a plain Python.

Coordinate frames (same as the 2026-10-09 capstone bags):
  world  : simulator world, z up, metres.
  eval   : crane-front frame, x = dx*(world_x - ox), y = sy*(world_y - oy), z = world_z.
  OS1_A  : LiDAR frame, points are published in this frame.
  camera_A : USD camera convention (-Z forward, +Y up, +X right); tf_static stores this pose.
"""
import json
import math
import os

import numpy as np

import rosbag_io as rb


# --------------------------------------------------------------------------- math
def quat_to_mat(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_quat_xyzw(yaw_deg):
    h = math.radians(yaw_deg) / 2
    return [0.0, 0.0, math.sin(h), math.cos(h)]


def box_from_corners(corners):
    """GT box_corners_world (0-3 bottom ring, 4-7 top ring) -> centre, size [L, W, H], yaw (deg).

    Local +x runs along edge 0->1. The corners are the authoritative box: for some objects
    (e.g. G_telehandler_00) world_yaw_deg disagrees with world_quaternion_wxyz, and the corners
    follow the quaternion.
    """
    c = np.asarray(corners, float)
    e01 = c[1, :2] - c[0, :2]
    e12 = c[2, :2] - c[1, :2]
    L, W = float(np.linalg.norm(e01)), float(np.linalg.norm(e12))
    H = float(c[4:, 2].mean() - c[:4, 2].mean())
    yaw = math.degrees(math.atan2(e01[1], e01[0]))
    ortho = abs(float(np.dot(e01, e12))) / max(L * W, 1e-9)
    return dict(center=c.mean(0).tolist(), size=[L, W, H], yaw_deg=yaw, non_orthogonality=ortho)


# --------------------------------------------------------------------------- rig + scenes
def rig_from_bag(bag_path):
    """Sensor rig (poses, intrinsics, scan layout) measured from an existing capstone bag."""
    r = rb.BagReader(bag_path)
    tfs = {t["child"]: t for t in rb.read_tf(r.first("/tf_static"))}
    ci = rb.read_caminfo(r.first("/camera_info"))
    lid = r.messages("/point_cloud_A")
    m0 = rb.read_pc2(lid[0][1])
    stamps = [rb.read_pc2(b)["t"] for _, b in lid[:30]]
    msg_dt = float(np.median(np.diff(stamps)))
    # elevation span of the beams, from one full revolution (3 consecutive sector messages)
    pts = np.concatenate([rb.pc2_xyz(rb.read_pc2(b)) for _, b in lid[30:33]]).astype(float)
    rng = np.linalg.norm(pts, axis=1)
    el = np.degrees(np.arcsin(pts[:, 2] / rng))
    # per-beam elevation: the buffer is (columns x channels) with channels varying fastest
    raw = np.frombuffer(m0["data"], np.float32).reshape(-1, 128, m0["point_step"] // 4)[:, :, :3].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        el_grid = np.degrees(np.arcsin(raw[..., 2] / np.linalg.norm(raw, axis=2)))
    beams = np.nanmedian(el_grid, axis=0)
    return dict(
        source_bag=bag_path.replace("\\", "/").split("/")[-1],
        lidar=dict(
            frame="OS1_A", parent="world", t=tfs["OS1_A"]["t"], q_xyzw=tfs["OS1_A"]["q_xyzw"],
            model="Ouster OS1 (128 channels)", channels=128,
            elevation_deg=[round(float(el.min()), 2), round(float(el.max()), 2)],
            beam_elevations_deg=[round(float(v), 3) for v in beams],
            buffer_layout="columns x channels (channel index varies fastest)",
            rotation_hz=round(1.0 / (msg_dt * 3), 3), sectors_per_rev=3,
            points_per_msg=int(m0["w"]), max_range_m=round(float(rng.max()) + 0.5, 1),
        ),
        camera=dict(
            frame="camera_A", parent="world", t=tfs["camera_A"]["t"], q_xyzw=tfs["camera_A"]["q_xyzw"],
            convention="usd", width=ci["w"], height=ci["h"], K=ci["K"], D=ci["D"],
        ),
        protocol=dict(sim_hz=round(1.0 / msg_dt, 3), stabilize_frames=30, measurement_frames=30, lidar_msgs_per_frame=3),
    )


def scene_from_gt(gt, rig):
    objs = []
    for g in gt["ground_truth"]:
        box = box_from_corners(g["box_corners_world"])
        objs.append(dict(
            object_id=g["object_id"], object_class=g["object_class"], label=g["label"],
            super_label=g["super_label"], stage_label=g["stage_label"],
            eval_position=g["eval_position"], eval_yaw_deg=g["eval_yaw_deg"],
            world_position=g["world_position"], world_yaw_deg=g["world_yaw_deg"],
            world_quaternion_wxyz=g["world_quaternion_wxyz"], box_center_world=g["box_center_world"],
            box_corners_world=g["box_corners_world"],
            proxy=dict(center=box["center"], size=box["size"], yaw_deg=box["yaw_deg"]),
            **({"moving": True, "motion": g["motion"]} if g.get("moving") else {}),
        ))
    rig = json.loads(json.dumps(rig))
    p = rig["protocol"]
    p["measurement_frames"] = gt["measurement_frames"]
    moving = [o for o in objs if o.get("moving")]
    hz = p["sim_hz"]
    if moving:
        # dynamic scenes (S7): camera every 2 steps, measuring starts 0.4 s before the first object moves
        p.update(camera_every=2, stabilize_frames=28)
        k_meas = round((min(o["motion"]["epoch_sim_s"] for o in moving) - 0.4) * hz)
        p["sim_t0_ns"] = int(round((k_meas - p["stabilize_frames"] * 2 - 2) * 1e9 / hz))
    else:
        p.update(camera_every=3, stabilize_frames=30, sim_t0_ns=19_598_000_000_000)
    sc = dict(schema="capstone-isaac-scene-v1", case_name=gt["case_name"], bag_name=gt["bag_name"],
              measurement_frames=gt["measurement_frames"], eval_frame=gt["eval_frame"], rig=rig, objects=objs)
    if rig["lidar"]["points_per_msg"] == 3 * 153600:
        # 2nd release (2026-11-22): camera on every 30 Hz step, one full-revolution LiDAR message every 0.1 s
        sc["site"] = "b2"
        p.update(mode="b2", sim_hz=30.0, camera_every=1, lidar_every=3, stabilize_frames=60, lidar_msgs_per_frame=1)
        p.pop("sim_t0_ns", None)
    return sc


def motion_path_point(m, t_s):
    """Eval-frame (x, y) on a 'waypoints' motion at sim time t_s. hold_s[i] is a wait at point i before leaving
    it (2nd release), seg_speeds_mps a speed per segment."""
    pts = np.asarray(m["points"], float)
    seg = np.diff(pts, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    sp = m.get("seg_speeds_mps") or [m["speed_mps"]] * len(seg)
    hold = list(m.get("hold_s") or []) + [0.0] * (len(pts) + 1)
    dur = [lens[i] / max(sp[i], 1e-9) for i in range(len(seg))]
    cycle = sum(dur) + sum(hold[: len(seg)])
    t = t_s - m["epoch_sim_s"]
    if t <= 0:
        return pts[0]
    if m.get("loop") and cycle > 0:
        t = t % cycle
    for i in range(len(seg)):
        if t < hold[i]:
            return pts[i]
        t -= hold[i]
        if t < dur[i]:
            return pts[i] + seg[i] * (t / dur[i] if dur[i] > 0 else 1.0)
        t -= dur[i]
    return pts[-1]


def motion_distance(m, t_s):
    """Metres walked along a 'waypoints' motion by sim time t_s (holds count as standing still; loops keep adding)."""
    pts = np.asarray(m["points"], float)
    lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    sp = m.get("seg_speeds_mps") or [m["speed_mps"]] * len(lens)
    hold = list(m.get("hold_s") or []) + [0.0] * (len(pts) + 1)
    dur = [lens[i] / max(sp[i], 1e-9) for i in range(len(lens))]
    cycle = sum(dur) + sum(hold[: len(lens)])
    t = t_s - m["epoch_sim_s"]
    if t <= 0:
        return 0.0
    base = 0.0
    if m.get("loop") and cycle > 0:
        base = (t // cycle) * float(lens.sum())
        t = t % cycle
    d = 0.0
    for i in range(len(lens)):
        if t < hold[i]:
            return base + d
        t -= hold[i]
        if t < dur[i]:
            return base + d + lens[i] * (t / dur[i] if dur[i] > 0 else 1.0)
        t -= dur[i]
        d += lens[i]
    return base + d


def motion_offset(obj, t_s, scene):
    """World-frame displacement (dx, dy) of a moving object at sim time t_s relative to its gt.json pose.
    Supports the 'waypoints' motion of the recordings: an eval-frame polyline driven at speed_mps
    starting at epoch_sim_s (optionally with per-point holds and per-segment speeds)."""
    m = obj.get("motion")
    if not m:
        return 0.0, 0.0
    if m.get("type") != "waypoints":
        raise ValueError(f"unsupported motion type {m.get('type')} for {obj['object_id']}")
    e = motion_path_point(m, t_s)
    ef = scene["eval_frame"]
    de = e - np.asarray(obj["eval_position"][:2], float)  # eval-frame displacement
    return float(de[0] / ef["dx"]), float(de[1] / ef["sy"])


def motion_end_s(m):
    """Sim time at which a 'waypoints' motion reaches its last point (holds included)."""
    pts = np.asarray(m["points"], float)
    lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    sp = m.get("seg_speeds_mps") or [m["speed_mps"]] * len(lens)
    hold = list(m.get("hold_s") or [])[: len(lens)]
    return m["epoch_sim_s"] + float(sum(l / max(v, 1e-9) for l, v in zip(lens, sp))) + float(sum(hold))


def crane_travel(scene, t_s):
    """Crane drive along +x (2nd release S10): metres travelled at sim time t_s, 0 for a static crane."""
    c = scene.get("crane_motion")
    if not c:
        return 0.0
    return max(0.0, (t_s - c["t_start_s"]) * c["speed_mps"])


def load_scene(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def scene_info_json(scene):
    """The /eval/scene_info payload (capstone-scene-v1), rebuilt from the scene file."""
    keys = ["object_id", "object_class", "eval_position", "eval_yaw_deg", "world_position", "world_quaternion_wxyz",
            "world_yaw_deg", "box_corners_world", "box_center_world", "label", "super_label", "stage_label"]
    gt = []
    for o in scene["objects"]:
        d = {k: o[k] for k in keys[:9]}
        if o.get("moving"):  # the recordings list the motion of moving objects between box_center_world and label
            d.update(moving=True, motion=o["motion"])
        d.update({k: o[k] for k in keys[9:]})
        gt.append(d)
    return json.dumps(dict(schema="capstone-scene-v1", case_name=scene["case_name"], bag_name=scene["bag_name"],
                           measurement_frames=scene["measurement_frames"], eval_frame=scene["eval_frame"],
                           ground_truth=gt), separators=(",", ":"))


def ground_truth_json(scene, state, frame_index, camera_stamp_ns, lidar_stamps_ns):
    """The /eval/ground_truth payload (evb-gt-v1) for one camera frame. Moving objects carry their pose,
    box corners and ground_truth_at_lidar for this frame, like the S7 recordings."""
    objs = []
    ef = scene["eval_frame"]
    crane = scene.get("crane_motion")
    trav = crane_travel(scene, camera_stamp_ns * 1e-9 + (crane or {}).get("gt_lag_s", 0.0)) if crane else 0.0
    for o in scene["objects"]:
        ex, ey, ez = o["eval_position"]
        ex = ex - trav * ef["dx"]
        wx, wy, wz = o["world_position"]
        d = dict(object_id=o["object_id"], object_class=o["object_class"], label=o["label"],
                 super_label=o["super_label"], yaw_deg=o["eval_yaw_deg"])
        if o.get("moving"):
            dx, dy = motion_offset(o, camera_stamp_ns * 1e-9, scene)
            lid_t = lidar_stamps_ns[len(lidar_stamps_ns) // 2] if lidar_stamps_ns else camera_stamp_ns
            lx, ly = motion_offset(o, lid_t * 1e-9, scene)
            ltr = crane_travel(scene, lid_t * 1e-9 + (crane or {}).get("gt_lag_s", 0.0)) if crane else trav
            d.update(ground_truth=dict(x=ex + dx * ef["dx"], y=ey + dy * ef["sy"], z=ez),
                     ground_truth_world=dict(x=wx + dx, y=wy + dy, z=wz),
                     world_yaw_deg=o["world_yaw_deg"], world_quaternion_wxyz=o["world_quaternion_wxyz"],
                     box_center_world=(np.asarray(o["box_center_world"]) + [dx, dy, 0]).tolist(),
                     box_corners_world=(np.asarray(o["box_corners_world"]) + [dx, dy, 0]).tolist(), moving=True,
                     ground_truth_at_lidar=dict(x=ex + trav * ef["dx"] - ltr * ef["dx"] + lx * ef["dx"], y=ey + ly * ef["sy"], z=ez, stamp_ns=int(lid_t)))
            if state not in ("MEASURING", "SKIPPED") or not lidar_stamps_ns:  # the recordings carry it only on frames with LiDAR
                d.pop("ground_truth_at_lidar")
        else:
            d.update(ground_truth=dict(x=ex, y=ey, z=ez), ground_truth_world=dict(x=wx, y=wy, z=wz),
                     world_yaw_deg=o["world_yaw_deg"], world_quaternion_wxyz=o["world_quaternion_wxyz"],
                     box_center_world=o["box_center_world"])
        d["stage_label"] = o["stage_label"]
        objs.append(d)
    with_lidar = state in ("MEASURING", "SKIPPED")
    extra = {"crane_travel_m": round(trav, 6)} if crane else {}
    return json.dumps(dict(
        schema="evb-gt-v1", case_name=scene["case_name"], bag_name=scene["bag_name"],
        measurement_state=state, measurement_frame_index=frame_index if state == "MEASURING" else -1,
        stamp=dict(sec=int(camera_stamp_ns // 1_000_000_000), nanosec=int(camera_stamp_ns % 1_000_000_000)),
        camera_stamp_ns=int(camera_stamp_ns),
        lidar_stamps_ns=[int(x) for x in lidar_stamps_ns] if with_lidar else None,
        lidar_dt_s=(lidar_stamps_ns[len(lidar_stamps_ns) // 2] - camera_stamp_ns) * 1e-9 if with_lidar and lidar_stamps_ns else None,
        frame_id="world", objects=objs, **extra), separators=(",", ":"))


def to_eval(scene, pts_world):
    ef = scene["eval_frame"]
    p = np.asarray(pts_world, float)
    return np.stack([ef["dx"] * (p[:, 0] - ef["ox"]), ef["sy"] * (p[:, 1] - ef["oy"]), p[:, 2]], 1)


# --------------------------------------------------------------------------- recording protocol
class Recorder:
    """Writes a bag with the same topics and timing protocol as the capstone recordings.

    The simulator runs at sim_hz (30 Hz) and every step yields one 120-degree LiDAR sector message.
    A camera frame is taken every `camera_every` steps (3 for the static scenes, 2 for S7) and is paired
    with the LiDAR messages of the step before, the same step and the step after. The run is
    `stabilize_frames` STABILIZING frames, then MEASURING frames until `measurement_frames` complete ones
    exist (a frame missing one of its three LiDAR messages is SKIPPED, as in the recordings), then FINISHED.
    """

    def __init__(self, scene, out_dir, sim_t0_ns=None, schedule=None):
        self.scene = scene
        self.rig = scene["rig"]
        self.p = self.rig["protocol"]
        self.w = rb.BagWriter(out_dir)
        self.b2 = self.p.get("mode") == "b2"
        self.crane = scene.get("crane_motion")
        self.sched = schedule
        if schedule:  # replay mode: topic table of the original; everything else is written by run_replay
            kinds = {"sensor_msgs/msg/CameraInfo": "caminfo", "rosgraph_msgs/msg/Clock": "clock", "sensor_msgs/msg/PointCloud2": "pc2",
                     "sensor_msgs/msg/Image": "image", "tf2_msgs/msg/TFMessage": "tf", "std_msgs/msg/String": "string"}
            for t in schedule["topics"]:
                self.w.add_topic(t["name"], kinds[t["type"]], t["qos"], tid=t["id"])
            self.hz = self.p["sim_hz"]
            self.dt_ns = int(round(1e9 / self.hz))
            first = min(m[2] for m in schedule["messages"] if m[0] in ("/rgb", "/point_cloud_A", "/camera_info"))
            self.k = int(round(first * self.hz / 1e9)) - 1  # the first step lands on the first sensor stamp
            self.t = int(round(self.k * 1e9 / self.hz))
            return
        tf_topic = ("/tf", "tf", "") if self.crane else ("/tf_static", "tf", rb.TF_STATIC_QOS)
        for name, kind, qos in [("/camera_info", "caminfo", ""), ("/clock", "clock", ""),
                                ("/point_cloud_A", "pc2", ""), ("/rgb", "image", ""),
                                tf_topic, ("/eval/ground_truth", "string", ""),
                                ("/eval/scene_info", "string", "")]:
            self.w.add_topic(name, kind, qos)
        self.hz = self.p["sim_hz"]
        self.dt_ns = int(round(1e9 / self.hz))
        t0 = sim_t0_ns if sim_t0_ns is not None else self.p.get("sim_t0_ns", 19_598_000_000_000)
        self.k = int(round(t0 * self.hz / 1e9))  # step counter; stamps are k / sim_hz exactly, like the recordings
        self.t = int(round(self.k * 1e9 / self.hz))
        L, C = self.rig["lidar"], self.rig["camera"]
        if not self.crane:
            self.w.write("/tf_static", self.t, rb.ser_tf(self.t, [
                dict(parent="world", child=L["frame"], t=L["t"], q_xyzw=L["q_xyzw"]),
                dict(parent="world", child=C["frame"], t=C["t"], q_xyzw=C["q_xyzw"])]))
        self.w.write("/eval/scene_info", self.t, rb.ser_string(scene_info_json(scene)))

    def sensor_tf(self, t_ns):
        L, C = self.rig["lidar"], self.rig["camera"]
        tr = crane_travel(self.scene, t_ns * 1e-9)
        return [dict(parent="world", child=L["frame"], t=[L["t"][0] + tr, L["t"][1], L["t"][2]], q_xyzw=L["q_xyzw"]),
                dict(parent="world", child=C["frame"], t=[C["t"][0] + tr, C["t"][1], C["t"][2]], q_xyzw=C["q_xyzw"])]

    def next_time_ns(self):
        """Sim time the next step will reach (pose moving objects for it before stepping)."""
        return int(round((self.k + 1) * 1e9 / self.hz))

    def step(self, lidar_xyz_sensor):
        """Advance one step: clock + one LiDAR message (points in the OS1_A frame), or only the clock when
        the sensor produced no output (None). Returns (stamp_ns, had_lidar)."""
        self.k += 1
        self.t = int(round(self.k * 1e9 / self.hz))
        self.w.write("/clock", self.t, rb.ser_clock(self.t))
        if lidar_xyz_sensor is not None:
            width = self.rig["lidar"]["points_per_msg"]
            self.w.write("/point_cloud_A", self.t + 1, rb.ser_pc2(
                self.t, self.rig["lidar"]["frame"], lidar_xyz_sensor, width=width if len(lidar_xyz_sensor) <= width else None))
        return self.t, lidar_xyz_sensor is not None

    def frame(self, rgb, cam_t, state, frame_index, lidar_stamps):
        C = self.rig["camera"]
        self.w.write("/camera_info", cam_t + 2, rb.ser_caminfo(cam_t, C["frame"], C["width"], C["height"], C["K"], C["D"]))
        self.w.write("/rgb", cam_t + 3, rb.ser_image(cam_t, C["frame"], rgb))
        self.w.write("/eval/ground_truth", cam_t + self.dt_ns + 4, rb.ser_string(
            ground_truth_json(self.scene, state, frame_index, cam_t, lidar_stamps)))

    def run(self, step_fn, render_fn, pose_fn=None, log=print):
        """step_fn(sector_index) -> (N,3) LiDAR points in OS1_A for that step, or None.
        render_fn() -> (H,W,3|4) uint8 RGB of camera_A at the current step.
        pose_fn(t_ns), if given, is called before every step with that step's sim time."""
        every, n_stab, n_meas = self.p["camera_every"], self.p["stabilize_frames"], self.p["measurement_frames"]
        hist = []
        state_ = {"sector": 0}

        def do_step():
            if pose_fn:
                pose_fn(self.next_time_ns())
            hist.append(self.step(step_fn(state_["sector"])))
            state_["sector"] = (state_["sector"] + 1) % self.rig["lidar"]["sectors_per_rev"]

        do_step()  # the step before the first camera frame
        k = measured = 0
        cam_t = self.t
        while measured < n_meas:
            for _ in range(every - 1 if k else 1):
                do_step()
            cam_t, rgb = self.t, render_fn()  # camera frame on this step
            do_step()  # the step after completes the 3-message LiDAR window
            stamps = [t for t, ok in hist[-3:] if ok]
            if k < n_stab:
                state, idx = "STABILIZING", -1
            elif len(stamps) == 3:
                state, idx = "MEASURING", measured
                measured += 1
            else:
                state, idx = "SKIPPED", -1
            self.frame(rgb, cam_t, state, idx, stamps if state != "STABILIZING" else [])
            if k % 30 == 0:
                log(f"  frame {k + 1} {state} (measured {measured}/{n_meas})")
            k += 1
        self.w.write("/eval/ground_truth", self.t + self.dt_ns, rb.ser_string(
            ground_truth_json(self.scene, "FINISHED", -1, cam_t, [])))
        self.w.close()

    def run_replay(self, step_fn, render_fn, pose_fn=None, log=print):
        """Replay the original bag's message schedule (b2/sched): the same messages, stamps, record times and
        order, dropped frames included. The sim steps at 30 Hz; images and LiDAR revolutions are taken on the
        steps whose stamps the original carries, the other topics are computed for the stamps they carry."""
        import re as _re
        msgs = self.sched["messages"]
        key = lambda ns: int(round(ns * self.hz / 1e9))
        need_rgb = {key(m[2]) for m in msgs if m[0] == "/rgb"}
        need_pc = {key(m[2]) for m in msgs if m[0] == "/point_cloud_A"}
        every = self.p.get("lidar_every", 3)
        width = self.rig["lidar"]["points_per_msg"]
        L, C = self.rig["lidar"], self.rig["camera"]
        rgb_c, pc_c = {}, {}
        n = 0

        def advance(k_target):
            while self.k < k_target:
                if pose_fn:
                    pose_fn(self.next_time_ns())
                publish = (self.k + 1) % every == 0
                pts = step_fn(publish)
                self.k += 1
                self.t = int(round(self.k * 1e9 / self.hz))
                if self.k in need_rgb:
                    rgb_c[self.k] = render_fn()
                if publish and self.k in need_pc and pts is not None:
                    pc_c[self.k] = pts

        for m in msgs:
            topic, rec, st = m[0], m[1], m[2]
            if topic == "/rgb":
                advance(key(st))
                self.w.write(topic, rec, rb.ser_image(st, C["frame"], rgb_c.pop(key(st))))
                n += 1
                if n % 60 == 0:
                    log(f"  replay: {n} images, sim t {self.t * 1e-9:.3f}")
            elif topic == "/point_cloud_A":
                advance(key(st))
                pts = pc_c.pop(key(st), None)
                if pts is None:
                    log(f"  replay: no LiDAR output for {st}, writing an empty revolution")
                    pts = np.zeros((width, 3), np.float32)
                elif getattr(self, "lidar_post", None) is not None:  # sensor model (2nd-release site: measured background)
                    pts = self.lidar_post(pts, st)
                self.w.write(topic, rec, rb.ser_pc2(st, L["frame"], pts, width=width if len(pts) <= width else None))
            elif topic == "/camera_info":
                self.w.write(topic, rec, rb.ser_caminfo(st, C["frame"], C["width"], C["height"], C["K"], C["D"]))
            elif topic == "/clock":
                self.w.write(topic, rec, rb.ser_clock(st))
            elif topic == "/tf":
                # the stamp is rounded to 0.1 ms in the recordings; the pose is the one of the sim step it belongs to
                self.w.write(topic, rec, rb.ser_tf(st, self.sensor_tf(int(round(key(st) * 1e9 / self.hz)))))
            elif topic == "/tf_static":
                self.w.write(topic, rec, rb.ser_tf(st, [dict(parent="world", child=L["frame"], t=L["t"], q_xyzw=L["q_xyzw"]),
                                                        dict(parent="world", child=C["frame"], t=C["t"], q_xyzw=C["q_xyzw"])]))
            elif topic == "/eval/scene_info":
                self.w.write(topic, rec, rb.ser_string(scene_info_json(self.scene)))
            elif topic == "/eval/ground_truth":
                g = m[3]
                self.w.write(topic, rec, rb.ser_string(ground_truth_json(self.scene, g["state"], g["index"], st, g["lidar"] or [])))
            else:
                raise ValueError("unknown topic in schedule: " + topic)
        self.w.close()
        meta = self.sched.get("metadata")
        if meta:
            # same counts and record times as the original -> its metadata.yaml (topic order included) is ours word for word
            ok = f"nanoseconds_since_epoch: {self.w.t_min}" in meta and f"nanoseconds: {self.w.t_max - self.w.t_min}" in meta
            want = {}
            for m in msgs:
                want[m[0]] = want.get(m[0], 0) + 1
            ok &= want == {t: c for t, c in self.w.counts.items() if c} and f"message_count: {sum(want.values())}\n" in meta
            if ok:
                with open(os.path.join(self.w.dir, "metadata.yaml"), "w", encoding="utf-8", newline="") as f:
                    f.write(meta)
                log("  replay: counts and record times equal the original; metadata.yaml written as in the original")
            else:
                log("  replay: metadata differs from the original, kept the generated one")

    def run_b2(self, step_fn, render_fn, pose_fn=None, log=print):
        """2nd-release protocol: every 30 Hz step is a camera frame; every third step (stamps on the 0.1 s grid)
        carries one full-revolution LiDAR message. step_fn() -> full revolution (N,3) in OS1_A when this step
        publishes LiDAR, else None; it is told via step_fn(publish) whether this step is a LiDAR step."""
        n_stab, n_meas = self.p["stabilize_frames"], self.p["measurement_frames"]
        every = self.p.get("lidar_every", 3)
        lid_dt = int(round(every * 1e9 / self.hz))
        width = self.rig["lidar"]["points_per_msg"]
        k = measured = 0
        while measured < n_meas:
            t_next = self.next_time_ns()
            if pose_fn:
                pose_fn(t_next)
            publish = (self.k + 1) % every == 0
            pts = step_fn(publish)
            self.k += 1
            self.t = int(round(self.k * 1e9 / self.hz))
            self.w.write("/clock", self.t, rb.ser_clock(self.t))
            if self.crane:
                self.w.write("/tf", self.t + 1, rb.ser_tf(self.t, self.sensor_tf(self.t)))
            if publish and pts is not None:
                self.w.write("/point_cloud_A", self.t + 2, rb.ser_pc2(
                    self.t, self.rig["lidar"]["frame"], pts, width=width if len(pts) <= width else None))
            cam_t, rgb = self.t, render_fn()
            lid = int(round(cam_t / lid_dt)) * lid_dt  # the full revolution nearest to this camera frame
            if k < n_stab:
                state, idx = "STABILIZING", -1
            else:
                state, idx = "MEASURING", measured
                measured += 1
            self.frame(rgb, cam_t, state, idx, [lid] if state != "STABILIZING" else [])
            if k % 60 == 0:
                log(f"  frame {k + 1} {state} (measured {measured}/{n_meas})")
            k += 1
        self.w.write("/eval/ground_truth", self.t + self.dt_ns, rb.ser_string(
            ground_truth_json(self.scene, "FINISHED", -1, cam_t, [])))
        self.w.close()
