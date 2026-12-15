"""Korean control panel for --view / --stream: scenario switching, cameras, ground-truth boxes, LiDAR display,
playback with the recording protocol's measurement state, object list, original-frame comparison and exports."""
import base64
import datetime
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import omni.ui as ui
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom

import scene_lib as sl
# paths: folders of this repository unless set in the environment (see README)
_BAGS_1ST = os.environ.get("CAPSTONE_BAGS_1ST", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261009", "캡스톤디자인2_ROSbag_20261009"))
_BAGS_2ND = os.environ.get("CAPSTONE_BAGS_2ND", os.path.join(os.path.expanduser("~"), "Downloads", "rosbag_20261122", "캡스톤디자인2_ROSbag_2차_20261122"))

SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
KO_CLASS = {"car_sedan": "세단", "sedan_mid": "중형 세단", "suv_sportage": "SUV 스포티지", "suv_sorento": "SUV 쏘렌토",
            "van_starex": "승합차 스타렉스", "van_staria": "승합차 스타리아", "ambulance_staria": "구급차", "minibus": "미니버스",
            "bus": "버스", "fire_pumper": "소방차", "truck_flatbed": "평판 트럭", "forklift_electric": "전동 지게차",
            "telehandler": "텔레핸들러", "excavator": "굴착기", "truck_loaded": "트럭(적재)", "truck_empty": "트럭(빈 차)", "car": "승용차",
            "forklift": "지게차", "scissor_lift": "시저리프트", "bicycle": "자전거", "person": "사람", "air_compressor": "공기 압축기",
            "gas_cylinder_cart": "가스통 운반차", "drum_hand_truck": "드럼 운반차", "ibc_tank": "IBC 탱크", "industrial_drum": "드럼통",
            "pallet": "팔레트", "traffic_cone": "라바콘", "hand_cart": "바구니 수레", "storage_rack": "캔틸레버 선반", "keel_block": "받침 블록",
            "cargo_pile": "화물 더미", "static_prop": "고정 상자", "palletized_wood_crate": "팔레트 나무상자", "wood_crate": "나무상자"}
GROUPS = [("cap01a", "S1a 클래스 갤러리 · 차량 8종과 사람", "1_S1a"), ("cap01b", "S1b 클래스 갤러리 · 소품 14종", "2_S1b"),
          ("cap02", "S2 거리 스윕 · 사람 3명", "3_S2"), ("s10_yaw", "S4 차량 방향 · 8방향", "4_S4"), ("cap07", "S7 트럭 횡단 · 이동 객체", "5_S7"),
          ("cap9", "접근 시나리오 · 새로 만든 장면 3개", ""),
          ("capstone_b2", "2차 녹화 (11/22) · 새 현장 10개", "")]
ORIG_ROOT_B2 = _BAGS_2ND
B2_LABEL = {"01": "S1 거리 스윕 · 사람 6명", "02": "S2 거리 스윕 · 차량 3대", "03": "S3 사람·차량 혼합",
            "04": "S4 사람 다가옴·멀어짐", "06": "S5 승용차 6종", "07": "S6 대형 차량 4종", "08": "S7 사람 방향 앞·옆·뒤",
            "09": "S8 사람 횡단", "10": "S9 지게차 다가옴", "12": "S10 크레인 이동 · 대각선 튀어나옴"}
B2_VIDEO = {"01": "1_S01", "02": "2_S02", "03": "3_S03", "04": "4_S04", "06": "5_S05", "07": "6_S06", "08": "7_S07",
            "09": "8_S08", "10": "9_S09", "12": "10_S10"}
ORIG_ROOT = _BAGS_1ST
QUALITY = {"보통 (선명, 흔들림 적음)": {"/rtx/post/aa/op": 4, "/rtx/directLighting/sampledLighting/samplesPerPixel": 2},
           "빠름 (움직임 우선)": {"/rtx/post/aa/op": 3, "/rtx/post/dlss/execMode": 2, "/rtx/directLighting/sampledLighting/samplesPerPixel": 1},
           "고화질 (가장 안정)": {"/rtx/post/aa/op": 4, "/rtx/directLighting/sampledLighting/samplesPerPixel": 4}}


def bag_label(bag):
    if bag.startswith("capstone_b2_"):
        return B2_LABEL.get(bag.split("_")[2], bag)
    if bag.startswith("cap9"):  # synthetic approach scenes (risk_viz/make_approach_scenes.py)
        return {"cap90": "사람 접근 후 정지", "cap91": "지게차 접근 후 6 m 정지", "cap92": "트럭 접근 후 후진 이탈"}.get(bag[:5], "접근")
    if bag.startswith("cap02"):
        return "사람 줄까지 " + bag.split("_x")[1].split("_")[0].replace("m", " m")
    if "yaw" in bag:
        yaw = bag.split("yaw")[-1].split("_")[0]  # S4 names contain "yaw" twice (s10_yaw_sweep_..._yaw045)
        if bag.startswith("cap01"):
            return "정면" if yaw == "180" else "뒷면"
        return f"방향 {int(yaw)}°"
    return "트럭 횡단 (2 m/s)"


class ControlPanel:
    def __init__(self, c):
        self.c = c
        self.app, self.world, self.stage, self.scene = c["app"], c["world"], c["stage"], c["scene"]
        self.pr, self.env, self.here, self.log = c["pr"], c["env"], c["here"], c["log"]
        self.movers, self.pose = c["movers"], c["pose"]
        self.rig = self.scene["rig"]
        self.scene_dir = os.path.join(self.here, "scenes")
        self.bags = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(self.scene_dir, "*.json")) if not p.endswith("rig.json"))
        self.groups = GROUPS
        if "--stream" in c.get("flags", []):
            # shared over WebRTC: a scenario of the other site restarts Isaac and drops every viewer, so list only this site's
            here_b2 = self.scene.get("site") == "b2"
            self.bags = [b for b in self.bags if b.startswith("capstone_b2") == here_b2]
            self.groups = [g for g in GROUPS if any(b.startswith(g[0]) for b in self.bags)]
        self.playing, self.speed = True, 1.0
        # playback follows the wall clock (1x = real time, whatever the render rate); the scripted tour and the UI
        # self-test capture every frame, so they keep one sim step per rendered frame
        self.fixed_step = any(f in c.get("flags", []) for f in ("--demo", "--ui-test"))
        self._wall, self._fps = None, 0.0
        self.t = 0
        self.lidar_on, self.gt_on, self.backdrop_on, self.orig_on = False, True, False, True
        self.risk, self.risk_on, self.risk_win, self._risk_key, self._gt_before_risk = None, False, None, None, True
        self.pending, self.job, self.job_name, self.job_log = None, None, "", None
        self.frame = 0
        self.cam_step, self.cam_ang = 2.0, 5.0
        self.weather, self.hour = "맑음", 12.0
        self.quit = False
        self.rows = []
        self._dbg = None
        self._build_window()
        self._after_load()
        self.select_group_of(self.scene["bag_name"])
        self._set_quality(next(iter(QUALITY)))
        self.set_view("rec")
        self._show_cam()
        self._set_backdrop(False)

    # ---------------------------------------------------------------- scene state
    def _timing(self):
        p = self.rig["protocol"]
        self.dt_ns = int(round(1e9 / p["sim_hz"]))
        self.t0 = p.get("sim_t0_ns", 0)
        every = p.get("camera_every", 3)
        steps = (p["stabilize_frames"] + self.scene["measurement_frames"] + 1) * every
        self.t_end = self.t0 + steps * self.dt_ns
        for o in self.scene["objects"]:
            m = o.get("motion")
            if m:
                self.t_end = max(self.t_end, int((sl.motion_end_s(m) + 2.0) * 1e9))
        self.t = self.t0

    def _after_load(self):
        self._timing()
        self.ef = self.scene["eval_frame"]
        xs = [c[0] - self.ef["ox"] for o in self.scene["objects"] for c in o["box_corners_world"]]
        ys = [abs(c[1] - self.ef["oy"]) for o in self.scene["objects"] for c in o["box_corners_world"]]
        self.far, self.reach = max(max(xs), 30.0), max(max(ys), 10.0)
        self._build_gt()
        self._rebuild_objects()
        self.check_physics()
        self.lbl_title.text = self.scene["bag_name"]
        self.lbl_sub.text = f"{bag_label(self.scene['bag_name'])} · 객체 {len(self.scene['objects'])}개"
        self.slider_model.set_value(0.0)
        self.slider.max = (self.t_end - self.t0) * 1e-9
        self.slider.min = 0.0
        self._show_original()
        if hasattr(self, "lbl_perc"):
            self._show_perception()

    def do_load(self, bag):
        self.log("loading", bag)
        if self.c["load"](os.path.join(self.scene_dir, bag + ".json")) == "reopen":
            self.lbl_job.text = "다른 현장의 시나리오라서 창을 닫고 새로 엽니다 (약 1분)."
            self.quit = True
            return
        self.rig = self.scene["rig"]
        self._after_load()
        self.select_group_of(bag)

    def _build_gt(self):
        if self.stage.GetPrimAtPath("/World/GTBoxes"):
            self.stage.RemovePrim("/World/GTBoxes")
        UsdGeom.Xform.Define(self.stage, "/World/GTBoxes")
        mat = self.pr.omnipbr(self.stage, "GTGreen", (0, 255, 0), rough=1.0, emissive=(0.0, 1.0, 0.0), emissive_intensity=2500.0)
        self.gt_ops = []
        ox, oy = self.ef["ox"], self.ef["oy"]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        for o in self.scene["objects"]:
            base = f"/World/GTBoxes/{o['object_id']}"
            xf = UsdGeom.Xform.Define(self.stage, base)
            op = xf.AddTranslateOp()
            op.Set(Gf.Vec3d(0, 0, 0))
            if o.get("moving"):
                self.gt_ops.append((o, op))
            c = np.asarray(o["box_corners_world"], float) - [ox, oy, 0.0]
            for k, (a, b) in enumerate(edges):
                self.env._strut(f"{base}/e{k}", c[a], c[b], 0.035, mat)
                p = self.stage.GetPrimAtPath(f"{base}/e{k}")
                UsdGeom.PrimvarsAPI(p).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
        UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/GTBoxes")).GetVisibilityAttr().Set("inherited" if self.gt_on else "invisible")

    def check_physics(self):
        """Every object must stand on the ground and must not pass through another object."""
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
        gaps, boxes = {}, {}
        for o in self.scene["objects"]:
            path = "/World/Objects/" + o["object_id"]
            p = self.stage.GetPrimAtPath(path + "/fit" if o["object_class"] == "bicycle" else path)  # the bicycle without its rider
            if not p:
                continue
            b = bc.ComputeWorldBound(p)
            r = b.ComputeAlignedRange()
            if o["object_class"] != "person":  # bounds of a posed character come from its rest mesh, not its feet
                gaps[o["object_id"]] = r.GetMin()[2]
            m, rg = np.array(b.GetMatrix()).T, b.GetRange()
            lo, hi = np.array(rg.GetMin()), np.array(rg.GetMax())
            pts = np.array([[x, y, lo[2], 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
            boxes[o["object_id"]] = ((m @ pts.T).T[:, :2][[0, 1, 3, 2]], r.GetMin()[2], r.GetMax()[2])
        worst = max((abs(v) for v in gaps.values()), default=0.0)
        hits = []
        ids = list(boxes)

        def sep(A, B):
            for P in (A, B):
                for i in range(4):
                    e = P[(i + 1) % 4] - P[i]
                    n = np.array([-e[1], e[0]])
                    if (A @ n).max() < (B @ n).min() or (B @ n).max() < (A @ n).min():
                        return True
            return False
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if boxes[a][2] > boxes[b][1] and boxes[b][2] > boxes[a][1] and not sep(boxes[a][0], boxes[b][0]):
                    hits.append(f"{a} ↔ {b}")
        self.log("physics check:", {k: round(v, 3) for k, v in gaps.items() if abs(v) > 0.02}, "overlaps:", hits or "none")
        text = f"바닥 접지: 사람 제외 {len(gaps)}개 객체, 최대 오차 {worst * 100:.1f} cm"
        text += "\n겹침: 없음" if not hits else "\n박스 겹침 " + str(len(hits)) + "건: " + ", ".join(hits[:3])
        self.lbl_phys.text = text

    # ---------------------------------------------------------------- view actions
    def _world(self, x, y, z):
        return np.array([x + self.ef["ox"], y + self.ef["oy"], z])

    def set_view(self, kind, target=None):
        from omni.isaac.core.utils.viewports import set_camera_view
        from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport()
        if kind == "rec":
            C = self.rig["camera"]
            path = "/World/ViewRecCam"  # a copy, so orbiting the viewport can never move the recording camera
            cam = UsdGeom.Camera.Define(self.stage, path)
            ap = 2.0955
            cam.CreateHorizontalApertureAttr(ap)
            cam.CreateVerticalApertureAttr(ap * C["height"] / C["width"])
            cam.CreateFocalLengthAttr(ap * C["K"][0] / C["width"])
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 2000.0))
            xf = UsdGeom.Xformable(cam)
            xf.ClearXformOpOrder()
            x, y, z, w = C["q_xyzw"]
            xf.AddTranslateOp().Set(Gf.Vec3d(*C["t"]))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
            vp.camera_path = path
            return
        vp.camera_path = "/OmniverseKit_Persp"
        far, reach = self.far, self.reach
        presets = {"over": ((-14.0, -0.6 * reach - 8.0, 16.0 + 0.25 * far), (0.55 * far, 0.0, 0.0)),
                   "top": ((0.5 * far, -0.12 * far, 1.1 * far + 10.0), (0.5 * far, 0.0, 0.0)),
                   "left": ((0.5 * far, reach + 24.0, 9.0), (0.5 * far, 0.0, 1.0)),
                   "right": ((0.5 * far, -reach - 6.0, 9.0), (0.5 * far, 0.0, 1.0))}
        if kind == "object" and target is not None:
            c, d = target
            eye, tgt = (c[0] - 1.4 * d, c[1] - 1.1 * d, c[2] + 0.9 * d), c
        else:
            eye, tgt = presets[kind]
        set_camera_view(eye=self._world(*eye), target=self._world(*tgt), camera_prim_path="/OmniverseKit_Persp")

    # ---------------------------------------------------------------- free camera buttons
    def _cam(self):
        """Current viewport camera as (eye, yaw deg, pitch deg, focal); leaves the recording-camera copy for the free one."""
        from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport()
        src = self.stage.GetPrimAtPath(str(vp.camera_path))
        m = omni.usd.get_world_transform_matrix(src)
        eye = np.array(m.ExtractTranslation())
        f = np.array(m.TransformDir(Gf.Vec3d(0, 0, -1)))
        f /= np.linalg.norm(f)
        focal = UsdGeom.Camera(src).GetFocalLengthAttr().Get()
        return eye, np.degrees(np.arctan2(f[1], f[0])), np.degrees(np.arcsin(np.clip(f[2], -1, 1))), focal, vp

    def nudge(self, fwd=0.0, right=0.0, up=0.0, yaw=0.0, pitch=0.0, zoom=1.0):
        from omni.isaac.core.utils.viewports import set_camera_view
        eye, y, pi, focal, vp = self._cam()
        step, ang = self.cam_step, self.cam_ang
        y, pi = y + yaw * ang, float(np.clip(pi + pitch * ang, -89.0, 89.0))
        a, b = np.radians(y), np.radians(pi)
        f = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
        side = np.array([np.sin(a), -np.cos(a), 0.0])
        eye = eye + step * (fwd * f + right * side + up * np.array([0, 0, 1.0]))
        persp = "/OmniverseKit_Persp"
        cam = UsdGeom.Camera(self.stage.GetPrimAtPath(persp))
        cam.GetFocalLengthAttr().Set(float(np.clip(focal * zoom, 6.0, 120.0)))
        cam.GetHorizontalApertureAttr().Set(UsdGeom.Camera(self.stage.GetPrimAtPath(str(vp.camera_path))).GetHorizontalApertureAttr().Get())
        vp.camera_path = persp
        set_camera_view(eye=eye, target=eye + f * 10.0, camera_prim_path=persp)
        self._show_cam()

    def _show_cam(self):
        eye, y, pi, focal, _ = self._cam()
        e = eye - [self.ef["ox"], self.ef["oy"], 0.0]
        self.lbl_cam.text = f"위치 x {e[0]:.1f}, y {e[1]:.1f}, 높이 {e[2]:.1f} m · 방위 {y:.0f}° · 기울기 {pi:.0f}° · 초점거리 {focal:.1f} mm"

    def _set_weather(self, name=None, hour=None):
        self.weather = name or self.weather
        self.hour = self.hour if hour is None else hour
        self.pr.apply_weather(self.stage, self.weather, ox=self.ef["ox"], oy=self.ef["oy"], hour=self.hour)
        if hasattr(self.env, "weather"):
            self.env.weather(self.weather, self.hour)  # 2nd site: the photographed backdrop dims with the light
        self.lbl_weather.text = f"{self.weather} · {int(self.hour):02d}시 {int(self.hour % 1 * 60):02d}분"
        self.log("weather:", self.weather, self.hour)

    def toggle_lidar(self):
        self.lidar_on = not self.lidar_on
        self.btn_lidar.text = "LiDAR 점 끄기" if self.lidar_on else "LiDAR 점 켜기"
        rep = self.c["rep"]
        try:
            if self.lidar_on:
                self._dbg = rep.writers.get("RtxLidarDebugDrawPointCloudBuffer")
                self._dbg.initialize()
                self._dbg.attach([self.c["lidar_rp"]])
            elif self._dbg is not None:
                self._dbg.detach()
                self._dbg = None
                from omni.isaac.debug_draw import _debug_draw
                _debug_draw.acquire_debug_draw_interface().clear_points()
        except Exception as e:  # noqa: BLE001
            self.log("lidar display:", e)

    def toggle_gt(self):
        self.gt_on = not self.gt_on
        self.btn_gt.text = "정답 박스 끄기" if self.gt_on else "정답 박스 켜기"
        UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/GTBoxes")).GetVisibilityAttr().Set("inherited" if self.gt_on else "invisible")

    # ---------------------------------------------------------------- risk (주의 / 경고) display
    RISK_NAMES = {0: ("정상", 0xFF4AA316), 1: ("주의", 0xFF006AEA), 2: ("경고", 0xFF1419D7)}

    def toggle_risk(self):
        """Ground bands from the crane face (경고 0-2 m, 주의 2-5 m, 속도를 모를 때 주의 5-8 m) and a frame per object
        coloured by the team's risk rules over time (risk_viz/risk_eval.py), plus a level window."""
        self.risk_on = not self.risk_on
        if self.risk_on and self.risk is None:
            if self.here not in sys.path:
                sys.path.insert(0, self.here)
            from risk_viz import overlay as rov
            self.risk = rov.Live(self.stage, self.scene, self.log)
            self._set_backdrop(self.backdrop_on)  # the overlay hides the LiDAR-only stand-ins; keep the panel's choice
        p = self.stage.GetPrimAtPath("/World/RiskOverlay")
        if p:
            UsdGeom.Imageable(p).GetVisibilityAttr().Set("inherited" if self.risk_on else "invisible")
        if self.risk_on:
            self._gt_before_risk = self.gt_on
            if self.gt_on:
                self.toggle_gt()  # the risk frames replace the plain GT boxes
        elif self._gt_before_risk and not self.gt_on:
            self.toggle_gt()
        if self.risk_win is None and self.risk_on:
            self.risk_win = ui.Window("위험 단계", width=380, height=190)
            with self.risk_win.frame:
                with ui.VStack(spacing=6):
                    self.risk_lbl = ui.Label("", height=56, alignment=ui.Alignment.CENTER, style={"font_size": 44})
                    self.risk_sub = ui.Label("", height=24, alignment=ui.Alignment.CENTER, style={"font_size": 18})
                    self.risk_sub2 = ui.Label("", height=24, alignment=ui.Alignment.CENTER, style={"font_size": 18, "color": 0xFFB0B0B0})
        if self.risk_win is not None:
            self.risk_win.visible = self.risk_on
        self._risk_key = None
        self.btn_risk.text = "주의·경고 표시 끄기" if self.risk_on else "주의·경고 표시 켜기"
        self.lbl_risk.text = "" if not self.risk_on else "띠: 크레인 면에서 0~2 m 경고(빨강), 2~5 m 주의(주황), 5~8 m 속도를 모를 때 주의(노랑 점선). 박스 색: 객체별 단계."
        if self.risk_on:
            self._risk_tick()

    def _risk_tick(self):
        h = self.risk.update(self.t, self.scene)
        key = (h["level"], h["d"], h["ttc"])
        if key == self._risk_key:
            return
        self._risk_key = key
        name, col = self.RISK_NAMES[h["level"]]
        self.risk_lbl.text = name
        self.risk_lbl.style = {"font_size": 44, "color": col}
        self.risk_sub.text = "" if h["d"] is None else f"최근접 거리 {h['d']:.1f} m"
        self.risk_sub2.text = "TTC 없음" if h["ttc"] is None else f"TTC {h['ttc']:.1f} 초"
        self.btn_risk.text = f"주의·경고 표시 끄기 (지금 {name})"

    def _set_backdrop(self, on):
        self.backdrop_on = on
        for path in ("/World/Env/LidarBackdrop", "/World/Env/StructLidar"):
            p = self.stage.GetPrimAtPath(path)
            if p:
                UsdGeom.Imageable(p).GetVisibilityAttr().Set("inherited" if on else "invisible")
        self.btn_backdrop.text = "LiDAR 보조 구조물 숨기기" if on else "LiDAR 보조 구조물 보기"

    def _set_quality(self, name):
        import carb
        s = carb.settings.get_settings()
        for k, v in QUALITY[name].items():
            s.set(k, v)
        self.log("quality:", name)

    def _select(self, o):
        path = "/World/Objects/" + o["object_id"]
        omni.usd.get_context().get_selection().set_selected_prim_paths([path], True)
        c = np.asarray(o["box_corners_world"], float)
        off = sl.motion_offset(o, self.t * 1e-9, self.scene) if o.get("moving") else (0.0, 0.0)
        ctr = c.mean(0) - [self.ef["ox"], self.ef["oy"], 0.0] + [off[0], off[1], 0.0]
        h = float(c[:, 2].max() - c[:, 2].min())
        d = max(float(np.linalg.norm(c[0] - c[2])), h, 1.5)
        self.set_view("object", (tuple(ctr), d))

    def _show_original(self):
        bag = self.scene["bag_name"]
        b2 = os.path.join(self.here, "b2", "frames", bag + "_0000.png")
        if os.path.exists(b2):
            self.img_orig.source_url = b2.replace("\\", "/")
            self.img_orig.visible = self.orig_on
            return
        cache = os.path.join(self.here, "out", "ref", bag + ".jpg")
        src = os.path.join(self.here, "out", "report", "bags", bag + ".json")
        if not os.path.exists(cache) and os.path.exists(src):
            with open(src, encoding="utf-8") as f:
                uri = json.load(f)["img_orig"]
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            with open(cache, "wb") as f:
                f.write(base64.b64decode(uri.split(",", 1)[1]))
        self.img_orig.source_url = cache.replace("\\", "/") if os.path.exists(cache) else ""
        self.img_orig.visible = self.orig_on

    def toggle_original(self):
        self.orig_on = not self.orig_on
        self.img_orig.visible = self.orig_on
        self.btn_orig.text = "원본 사진 숨기기" if self.orig_on else "원본 사진 보기"

    def open_video(self):
        bag = self.scene["bag_name"]
        if bag.startswith("capstone_b2_"):
            tag = B2_VIDEO.get(bag.split("_")[2])
            hits = glob.glob(os.path.join(ORIG_ROOT_B2, "*mp4*", tag + "_*")) if tag else []
        else:
            tag = next((g[2] for g in GROUPS if bag.startswith(g[0])), None)
            hits = glob.glob(os.path.join(ORIG_ROOT, "*mp4*", tag + "*")) if tag else []
        if hits:
            os.startfile(hits[0])  # noqa: S606 - opens on this PC's default player
            self.lbl_job.text = "원본 영상을 이 PC의 플레이어로 열었습니다."
        else:
            self.lbl_job.text = "원본 영상을 찾지 못했습니다."

    # ---------------------------------------------------------------- team perception results (b2/perception.py)
    def _perc_paths(self):
        bag = self.scene["bag_name"]
        if not bag.startswith("capstone_b2_"):
            return None, None, None
        key = bag.split("_")[2]
        d = os.path.join(self.here, "out", "compare_b2", "perception")
        return key, os.path.join(d, f"{B2_VIDEO.get(key)}_isaac.mp4"), os.path.join(d, "perception_isaac.json")

    def _show_perception(self):
        key, mp4, js = self._perc_paths()
        if key is None:
            self.lbl_perc.text = "2차 녹화 시나리오에서만 있습니다."
            return
        try:
            r = json.load(open(js, encoding="utf-8"))[key]
        except Exception:  # noqa: BLE001
            self.lbl_perc.text = "이 시나리오의 인식 결과가 아직 없습니다 (b2/perception.py)."
            return
        pc = lambda v: "-" if v is None else f"{v * 100:.0f}%"
        nm = lambda v: "-" if v is None else f"{v:.2f} m"
        y, l, f = r["yolo"], r["lidar"], r["fusion"]
        self.lbl_perc.text = (f"카메라 YOLO: 재현율 {pc(y['recall'])}, 정밀도 {pc(y['precision'])}, 평균 IoU {y['mean_iou'] or '-'}, "
                              f"맞힌 박스 평균 신뢰도 {y['mean_conf_tp'] or '-'}\n"
                              f"LiDAR 검출기: 재현율 {pc(l['recall'])}, 크레인 면까지 거리 오차 중앙값 {nm(l['dist_err_median'])}, "
                              f"0.5 m 이내 {pc(l['dist_within_0_5m'])}\n"
                              f"센서융합: 찾음 {pc(f['found'])}, 거리 오차 중앙값 {nm(f['dist_err_median'])}, 0.5 m 이내 {pc(f['dist_within_0_5m'])}, "
                              f"위험 단계 일치 {pc(f['risk_level_agree'])}")

    def open_perception(self):
        key, mp4, _ = self._perc_paths()
        if mp4 and os.path.exists(mp4):
            os.startfile(mp4)  # noqa: S606 - opens on this PC's default player
            self.lbl_job.text = "인식 결과 영상을 이 PC의 플레이어로 열었습니다."
        else:
            self.lbl_job.text = "이 시나리오의 인식 결과 영상이 아직 없습니다."

    def snapshot(self):
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        d = os.path.join(self.here, "out", "캡처")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{self.scene['bag_name']}_{datetime.datetime.now():%H%M%S}.png")
        capture_viewport_to_file(get_active_viewport(), path)
        self.lbl_job.text = "화면 저장: " + path

    def _start_job(self, name, cmd):
        if self.job is not None and self.job.poll() is None:
            self.lbl_job.text = f"이미 진행 중입니다: {self.job_name}"
            return
        os.makedirs(os.path.join(self.here, "out", "logs"), exist_ok=True)
        self.job_log = os.path.join(self.here, "out", "logs", f"{name}_{datetime.datetime.now():%H%M%S}.log")
        env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUTF8": "1"}
        self.job = subprocess.Popen(cmd, cwd=self.here, env=env, stdout=open(self.job_log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
        self.job_name = {"record": "이 장면 녹화", "release": "원본 형식 내보내기"}.get(name, name)
        self.lbl_job.text = f"{self.job_name} 진행 중…"

    def record(self):
        """Recording needs the GPU memory this window holds: hand over to a helper that records and reopens the window."""
        path = os.path.join(self.scene_dir, self.scene["bag_name"] + ".json")
        os.makedirs(os.path.join(self.here, "out", "logs"), exist_ok=True)
        log_path = os.path.join(self.here, "out", "logs", f"record_{datetime.datetime.now():%H%M%S}.log")
        flags = [f for f in self.c["flags"] if f != "--ui-test" and not f.endswith("uitest")]
        subprocess.Popen([sys.executable, os.path.join(self.here, "photoreal", "record_then_view.py"), str(os.getpid()), sys.executable,
                          os.path.join(self.here, "run_isaac.py"), path, *flags],
                         stdout=open(log_path, "w", encoding="utf-8"), stderr=subprocess.STDOUT,
                         creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP, close_fds=True)
        self.log("recording helper started:", log_path)
        self.quit = True

    def export_release(self):
        self._start_job("release", [sys.executable, os.path.join(self.here, "make_release.py")])

    # ---------------------------------------------------------------- UI
    def _combo(self, items, fn, index=0):
        c = ui.ComboBox(index, *items, height=24)
        c.model.get_item_value_model().add_value_changed_fn(lambda m: fn(m.as_int))
        return c

    def select_group_of(self, bag):
        self.group = next((i for i, g in enumerate(self.groups) if bag.startswith(g[0])), 0)
        self.bag_idx = self._group_bags().index(bag) if bag in self._group_bags() else 0
        self.group_combo.model.get_item_value_model().set_value(self.group)
        self.bag_frame.rebuild()

    def _group_bags(self):
        return [b for b in self.bags if b.startswith(self.groups[self.group][0])]

    def _on_group(self, i):
        self.group, self.bag_idx = i, 0
        self.bag_frame.rebuild()

    def _build_bag_combo(self):
        def pick(i):
            self.bag_idx = i
        self._combo([bag_label(b) for b in self._group_bags()], pick, self.bag_idx)

    def _button(self, text, fn, **kw):
        return ui.Button(text, clicked_fn=fn, height=kw.pop("height", 26), **kw)

    def _build_window(self):
        self.group, self.bag_idx = 0, 0
        self.window = ui.Window("캡스톤 제어판", width=420, height=900)
        with self.window.frame:
            self.scroll = ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF)  # kept for --demo
            with self.scroll:
                with ui.VStack(spacing=6):
                    self.lbl_title = ui.Label("", height=18, word_wrap=True, style={"color": 0xFFB0D8FF})
                    self.lbl_sub = ui.Label("", height=18)
                    with ui.CollapsableFrame("시나리오", height=0):
                        with ui.VStack(spacing=4):
                            self.group_combo = self._combo([g[1] for g in self.groups], self._on_group)
                            self.bag_frame = ui.Frame(height=24, build_fn=self._build_bag_combo)
                            self._button("이 시나리오 불러오기", self._queue_load)
                    with ui.CollapsableFrame("시점", height=0):
                        with ui.VStack(spacing=4):
                            with ui.HStack(spacing=4, height=26):
                                self._button("녹화 카메라", lambda: self.set_view("rec"))
                                self._button("전체 조감", lambda: self.set_view("over"))
                                self._button("위에서", lambda: self.set_view("top"))
                            with ui.HStack(spacing=4, height=26):
                                self._button("왼쪽에서", lambda: self.set_view("left"))
                                self._button("오른쪽에서", lambda: self.set_view("right"))
                            with ui.HStack(height=24, spacing=6):
                                ui.Label("화질", width=40)
                                names = list(QUALITY)
                                self._combo(names, lambda i: self._set_quality(names[i]))
                            with ui.HStack(height=24, spacing=6):
                                ui.Label("날씨", width=40)
                                weathers = list(self.pr.WEATHER)
                                self._combo(weathers, lambda i: self._set_weather(weathers[i]))
                            with ui.HStack(height=24, spacing=6):
                                ui.Label("시각", width=40)
                                self.hour_model = ui.SimpleFloatModel(12.0)
                                ui.FloatSlider(self.hour_model, min=0.0, max=24.0, height=22)
                                self.hour_model.add_value_changed_fn(lambda m: self._set_weather(hour=m.as_float))
                            self.lbl_weather = ui.Label("맑음 · 12시 00분", height=18, style={"color": 0xFF9A9A9A, "font_size": 13})
                    with ui.CollapsableFrame("카메라 조종", height=0):
                        with ui.VStack(spacing=4):
                            self.lbl_cam = ui.Label("", height=0, word_wrap=True, style={"font_size": 13})
                            with ui.HStack(spacing=4, height=26):
                                self._button("앞으로", lambda: self.nudge(fwd=1))
                                self._button("뒤로", lambda: self.nudge(fwd=-1))
                                self._button("왼쪽으로", lambda: self.nudge(right=-1))
                                self._button("오른쪽으로", lambda: self.nudge(right=1))
                            with ui.HStack(spacing=4, height=26):
                                self._button("위로", lambda: self.nudge(up=1))
                                self._button("아래로", lambda: self.nudge(up=-1))
                                self._button("확대", lambda: self.nudge(zoom=1.15))
                                self._button("축소", lambda: self.nudge(zoom=1 / 1.15))
                            with ui.HStack(spacing=4, height=26):
                                self._button("왼쪽 보기", lambda: self.nudge(yaw=1))
                                self._button("오른쪽 보기", lambda: self.nudge(yaw=-1))
                                self._button("위쪽 보기", lambda: self.nudge(pitch=1))
                                self._button("아래쪽 보기", lambda: self.nudge(pitch=-1))
                            with ui.HStack(height=24, spacing=6):
                                ui.Label("이동", width=30)
                                moves = [0.5, 2.0, 5.0, 20.0]
                                self._combo([f"{m} m" for m in moves], lambda i: setattr(self, "cam_step", moves[i]), 1)
                                ui.Label("회전", width=30)
                                turns = [1.0, 5.0, 15.0, 45.0]
                                self._combo([f"{t:.0f}°" for t in turns], lambda i: setattr(self, "cam_ang", turns[i]), 1)
                    with ui.CollapsableFrame("표시", height=0):
                        with ui.VStack(spacing=4):
                            with ui.HStack(spacing=4, height=26):
                                self.btn_gt = self._button("정답 박스 끄기", self.toggle_gt)
                                self.btn_lidar = self._button("LiDAR 점 켜기", self.toggle_lidar)
                            self.btn_backdrop = self._button("LiDAR 보조 구조물 보기", lambda: self._set_backdrop(not self.backdrop_on))
                            self.btn_risk = self._button("주의·경고 표시 켜기", self.toggle_risk)
                            self.lbl_risk = ui.Label("", height=0, word_wrap=True, style={"color": 0xFF9A9A9A, "font_size": 13})
                            ui.Label("LiDAR 점은 매 프레임 120°씩 바뀌어 깜빡입니다. 필요할 때만 켜세요.", height=0, word_wrap=True,
                                     style={"color": 0xFF9A9A9A, "font_size": 13})
                    with ui.CollapsableFrame("재생", height=0):
                        with ui.VStack(spacing=4):
                            with ui.HStack(spacing=4, height=26):
                                self.btn_play = self._button("일시정지", self.toggle_play)
                                self._button("처음부터", self.restart)
                            with ui.HStack(spacing=4, height=26):
                                ui.Label("배속", width=30)
                                self._combo([f"{v:g}배" for v in SPEEDS], self._set_speed, SPEEDS.index(1.0))
                                self._button("◀ 한 프레임", lambda: self.step_frames(-1))
                                self._button("한 프레임 ▶", lambda: self.step_frames(1))
                            self.slider_model = ui.SimpleFloatModel(0.0)
                            self.slider = ui.FloatSlider(self.slider_model, min=0.0, max=6.0, height=22)
                            self.slider_model.add_value_changed_fn(self._on_slider)
                            self.lbl_state = ui.Label("", height=18)
                            self.lbl_speed = ui.Label("", height=18, style={"color": 0xFF9A9A9A, "font_size": 13})
                    with ui.CollapsableFrame("객체 (누르면 가까이 봅니다)", height=0):
                        self.obj_stack = ui.VStack(spacing=2, height=0)
                    with ui.CollapsableFrame("물리 점검", height=0):
                        with ui.VStack(spacing=4):
                            self.lbl_phys = ui.Label("", height=0, word_wrap=True)
                            self._button("다시 점검", self.check_physics)
                    with ui.CollapsableFrame("원본과 비교", height=0):
                        with ui.VStack(spacing=4):
                            self.img_orig = ui.Image("", height=200, fill_policy=ui.FillPolicy.PRESERVE_ASPECT_FIT)
                            with ui.HStack(spacing=4, height=26):
                                self.btn_orig = self._button("원본 사진 숨기기", self.toggle_original)
                                self._button("원본 영상 열기", self.open_video)
                    with ui.CollapsableFrame("인식 결과 (YOLO · LiDAR · 센서융합)", height=0):
                        with ui.VStack(spacing=4):
                            self.lbl_perc = ui.Label("", height=0, word_wrap=True, style={"font_size": 13})
                            self._button("인식 결과 영상 열기", self.open_perception)
                    with ui.CollapsableFrame("저장과 녹화", height=0):
                        with ui.VStack(spacing=4):
                            with ui.HStack(spacing=4, height=26):
                                self._button("화면 저장", self.snapshot)
                                self._button("이 장면 녹화", self.record)
                            ui.Label("녹화는 창을 닫고 진행한 뒤(약 1~2분) 창을 자동으로 다시 엽니다. 원격 접속은 그 뒤 새로고침하세요.", height=0, word_wrap=True,
                                     style={"color": 0xFF9A9A9A, "font_size": 13})
                            self._button("원본 형식으로 내보내기", self.export_release)
                            self.lbl_job = ui.Label("", height=0, word_wrap=True, style={"color": 0xFF9AD29A})

    def _queue_load(self):
        self.pending = self._group_bags()[self.bag_idx]

    def _rebuild_objects(self):
        self.obj_stack.clear()
        self.rows = []
        with self.obj_stack:
            for o in self.scene["objects"]:
                b = ui.Button("", height=24, clicked_fn=lambda ob=o: self._select(ob), style={"Button.Label": {"alignment": ui.Alignment.LEFT_CENTER}})
                self.rows.append((o, b))
        self._update_rows()

    def _update_rows(self):
        for o, b in self.rows:
            x, y = o["eval_position"][0], o["eval_position"][1]
            if o.get("moving"):
                dx, dy = sl.motion_offset(o, self.t * 1e-9, self.scene)
                x, y = x + dx, y + dy
            b.text = f"{KO_CLASS.get(o['object_class'], o['object_class'])}   x {x:.1f} m,  y {y:.1f} m,  거리 {np.hypot(x, y):.1f} m"

    def toggle_play(self):
        self.playing = not self.playing
        self.btn_play.text = "일시정지" if self.playing else "재생"

    def _set_speed(self, i):
        self.speed = SPEEDS[i]

    def step_frames(self, n):
        """Pause and move by whole camera frames (the recording's frame grid)."""
        if self.playing:
            self.toggle_play()
        every = self.rig["protocol"].get("camera_every", 3) * self.dt_ns
        k = round((self.t - self.t0) / every) + n
        self.t = self.t0 + int(np.clip(k, 0, (self.t_end - self.t0) // every)) * every
        self._push_pose()
        self._sync_slider()

    def _sync_slider(self):
        self._slider_guard = True
        self.slider_model.set_value((self.t - self.t0) * 1e-9)
        self._slider_guard = False
        self._update_state()
        if self.movers:
            self._update_rows()

    def restart(self):
        self.t = self.t0
        self._push_pose()

    def _on_slider(self, m):
        if not getattr(self, "_slider_guard", False):
            self.t = self.t0 + int(m.as_float * 1e9)
            self._push_pose()

    def _push_pose(self):
        self.pose(self.t)
        if self.scene.get("crane_motion"):  # the recording-camera view rides with the crane
            p = self.stage.GetPrimAtPath("/World/ViewRecCam")
            if p:
                C = self.rig["camera"]
                tr = sl.crane_travel(self.scene, self.t * 1e-9)
                UsdGeom.Xformable(p).GetOrderedXformOps()[0].Set(Gf.Vec3d(C["t"][0] + tr, C["t"][1], C["t"][2]))
        for o, op in self.gt_ops:
            dx, dy = sl.motion_offset(o, self.t * 1e-9, self.scene)
            op.Set(Gf.Vec3d(dx, dy, 0.0))

    def _update_state(self):
        p = self.rig["protocol"]
        every = p.get("camera_every", 3)
        fr = int((self.t - self.t0) / self.dt_ns) // every
        n_s, n_m = p["stabilize_frames"], self.scene["measurement_frames"]
        if fr < n_s:
            st = f"안정화 중 ({fr + 1}/{n_s})"
        elif fr < n_s + n_m:
            st = f"측정 중 ({fr - n_s + 1}/{n_m})"
        else:
            st = "측정 완료"
        self.lbl_state.text = f"{st} · {(self.t - self.t0) * 1e-9:.1f} / {(self.t_end - self.t0) * 1e-9:.1f} 초"

    def tick(self):
        self.frame += 1
        if self.pending:
            bag, self.pending = self.pending, None
            self.do_load(bag)
        now = time.perf_counter()
        el = 0.0 if self._wall is None else now - self._wall
        self._wall = now
        if el > 0:
            self._fps = 0.9 * self._fps + 0.1 / el if self._fps else 1.0 / el
        if self.playing:
            if self.fixed_step:
                self.t += int(self.dt_ns * self.speed)
            else:  # a stall (scene load, window drag) must not jump the clock
                self.t += int(min(el, 0.2) * 1e9 * self.speed)
            if self.t >= self.t_end:
                self.t = self.t0
            self._push_pose()
        if self.risk_on:
            self._risk_tick()
        if self.frame % 6 == 0:
            self._sync_slider()
            if self.playing and not self.fixed_step:
                cam_hz = 1e9 / (self.rig["protocol"].get("camera_every", 3) * self.dt_ns)
                self.lbl_speed.text = (f"실제 시간 기준 {self.speed:g}배 · 화면 {self._fps:.0f} fps"
                                       + (" · 화면이 느려 일부 프레임을 건너뜁니다" if self._fps < 0.95 * cam_hz * self.speed else ""))
            elif not self.playing:
                cam_hz = 1e9 / (self.rig["protocol"].get("camera_every", 3) * self.dt_ns)
                self.lbl_speed.text = f"일시정지 · 한 프레임 버튼은 녹화 카메라 1프레임(1/{cam_hz:.0f}초)씩 움직입니다"
        if self.job is not None and self.frame % 30 == 0 and self.job.poll() is not None:
            ok = self.job.returncode == 0
            self.lbl_job.text = f"{self.job_name} {'완료' if ok else '실패'} (기록: {self.job_log})"
            self.job = None
