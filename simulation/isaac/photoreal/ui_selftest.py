"""--ui-test: drive the panel without a person, capture the whole window, measure on-screen flicker, list untranslated text."""
import json
import os

import numpy as np
import omni.renderer_capture
import omni.usd
from PIL import Image


def run(ctl, tr, out, log):
    """Generator advanced once per rendered frame."""
    os.makedirs(out, exist_ok=True)
    cap = omni.renderer_capture.acquire_renderer_capture_interface()

    def shot(name):
        p = os.path.join(out, name + ".png")
        if os.path.exists(p):
            os.remove(p)
        cap.capture_next_frame_swapchain(p)
        return p

    def wait(n):
        for _ in range(n):
            yield

    def flicker(tag, n=6):
        ps = []
        for k in range(n):
            ps.append(shot(f"{tag}_{k}"))
            yield from wait(4)
        yield from wait(20)
        A = [np.asarray(Image.open(p).convert("L")).astype(np.float32) for p in ps if os.path.exists(p)]
        if len(A) < 2:
            log("flicker", tag, "no captures")
            return
        W = A[0].shape[1]
        A = np.stack(A)[:, 60:-60, 70:int(W * 0.68)]  # the viewport only
        d = np.abs(np.diff(A, axis=0))
        res[tag] = dict(mean=round(float(d.mean()), 3), p99=round(float(np.percentile(d, 99)), 2))
        log("flicker", tag, res[tag])

    res = {}
    yield from wait(60)
    if os.environ.get("UITEST_RISK"):  # 주의/경고 toggle: on, sweep the time line, off
        tr.run()
        ctl.toggle_risk()
        res["levels"] = []
        if ctl.playing:
            ctl.toggle_play()
        span = (ctl.t_end - ctl.t0) * 1e-9
        for k, f in enumerate([0.05, 0.3, 0.45, 0.6, 0.75, 0.9]):
            ctl.t = ctl.t0 + int(f * span * 1e9)
            ctl._push_pose()
            yield from wait(25)
            res["levels"].append((round(f * span, 1), ctl.risk_lbl.text, ctl.risk_sub.text, ctl.risk_sub2.text))
            log("risk", res["levels"][-1])
            shot(f"risk_on_{k}")
            yield from wait(10)
        ctl.toggle_risk()
        yield from wait(25)
        shot("risk_off")
        yield from wait(10)
        ctl.toggle_risk()
        yield from wait(25)
        shot("risk_on_again")
        yield from wait(10)
        res["gt_on_after_off"] = True
        json.dump(res, open(os.path.join(out, "risk.json"), "w"), indent=1, ensure_ascii=False)
        return
    if os.environ.get("UITEST_SPEED"):  # wall-clock playback: sim seconds per real second at each speed, then frame steps
        import time
        ctl.fixed_step = False
        ctl._wall = None
        tr.run()
        for i, v in enumerate([1.0, 4.0, 0.25]):
            ctl._set_speed([0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0].index(v))
            ctl.restart()
            yield from wait(5)
            t0, w0 = ctl.t, time.perf_counter()
            yield from wait(90)
            res[f"speed_{v:g}"] = round((ctl.t - t0) * 1e-9 / (time.perf_counter() - w0), 3)
            log("speed", v, "-> sim s per wall s", res[f"speed_{v:g}"], "|", ctl.lbl_speed.text)
        shot("speed_playing")
        yield from wait(10)
        a = ctl.t
        ctl.step_frames(1)
        b = ctl.t
        ctl.step_frames(-1)
        res["frame_step_s"] = round((b - a) * 1e-9, 4)
        res["frame_back_ok"] = ctl.t == b - int(res["frame_step_s"] * 1e9 + 0.5) or abs(ctl.t - (b - (b - a))) < 2e7
        log("frame step", res["frame_step_s"], "s;", ctl.lbl_state.text, "|", ctl.lbl_speed.text)
        yield from wait(20)
        shot("speed_paused")
        yield from wait(20)
        json.dump(res, open(os.path.join(out, "speed.json"), "w"), indent=1)
        return
    if os.environ.get("UITEST_QUICK"):
        tr.run()
        ctl.window.focus()
        yield from wait(30)
        ctl.nudge(fwd=3, up=1, pitch=-1, yaw=1, zoom=1.15)
        log("camera label:", ctl.lbl_cam.text)
        yield from wait(40)
        shot("camera_moved")
        yield from wait(20)
        ctl.set_view("over")
        ctl.set_view("rec")
        for k, name in enumerate(ctl.pr.WEATHER):
            ctl._set_weather(name)
            yield from wait(35)
            shot(f"weather_{k:02d}")
            yield from wait(15)
        ctl._set_weather("맑음")
        for h in (7.0, 17.0, 22.0):
            ctl._set_weather(hour=h)
            yield from wait(35)
            shot(f"hour_{int(h):02d}")
            yield from wait(15)
        log("quick ui test finished")
        return
    yield from wait(30)
    tr.run()
    yield from wait(30)
    shot("main")
    yield from wait(20)
    ctl.set_view("over")
    ctl.playing = False
    yield from wait(60)
    yield from flicker("no_lidar")
    ctl.toggle_lidar()
    yield from wait(40)
    yield from flicker("lidar_on")
    ctl.toggle_lidar()
    yield from wait(30)
    import carb
    st = carb.settings.get_settings()
    log("aa op now", st.get("/rtx/post/aa/op"), "ngx", st.get("/ngx/enabled"))
    for name, op in (("aa_fxaa", 2), ("aa_taa", 1), ("aa_dlss", 3), ("aa_dlaa", 4)):
        st.set("/rtx/post/aa/op", op)
        yield from wait(50)
        yield from flicker(name)
    st.set("/rtx/post/aa/op", 4)
    ctl.playing = True
    # property panel for several prim types, so their labels get listed
    sel = omni.usd.get_context().get_selection()
    for p in ("/World/Env/GroundConcrete", "/World/Env/Sun", "/World/Env/Sky", "/World/Objects", "/World/ViewRecCam", "/World/Looks/Concrete"):
        sel.set_selected_prim_paths([p], True)
        yield from wait(25)
        tr.run()
    yield from wait(30)
    shot("property")
    yield from wait(20)
    ctl.window.focus()
    yield from wait(20)
    tr.dump(os.path.join(out, "untranslated.txt"))
    shot("panel")
    yield from wait(20)
    # scenario switch and moving scene
    ctl.do_load("cap07_truck_crossing_25m_s00_static_run01")
    ctl.set_view("over")
    ctl.t = ctl.t0 + int(18e9)
    yield from wait(60)
    shot("s7")
    yield from wait(20)
    ctl.do_load("cap01b_gallery_props_18m_s00_yaw180_run01")
    ctl.set_view("rec")
    yield from wait(60)
    shot("s1b")
    yield from wait(20)
    with open(os.path.join(out, "flicker.json"), "w") as f:
        json.dump(res, f, indent=1)
    log("ui test finished")
    if os.environ.get("UITEST_RECORD"):
        ctl.record()
