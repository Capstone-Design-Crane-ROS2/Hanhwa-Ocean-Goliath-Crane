"""--demo DIR: scripted tour of the Korean control panel for the interim-report video (2026-11-09).

Every rendered frame of the tour is captured as the whole window (DIR/f_00000.png ...), 30 frames = 1 s of video.
The beats follow the narration in capstone_video/캡컷_추가소스/나레이션_isaac (line starts 0.6, 6.5, 13.4, 21.2, 29.8,
35.4, 42.8, 48.9 s): recording view -> original photo -> views -> GT boxes / LiDAR points -> scenario switching ->
truck crossing playback -> 11 weather presets + time of day -> object close-up + physics check -> save / record / export.
  python run_isaac.py scenes/cap01a_gallery_vehicles_25m_s00_yaw180_run01.json --view --demo out/demo_tour
"""
import os

import omni.renderer_capture

FPS = 30
END = 55.6
S7 = "cap07_truck_crossing_25m_s00_static_run01"


def ease(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


def run(ctl, tr, out, log):
    """Generator advanced once per rendered frame."""
    os.makedirs(out, exist_ok=True)
    cap = omni.renderer_capture.acquire_renderer_capture_interface()
    anim = {}

    # ---------------------------------------------------------------- panel scrolling
    def scroll_target(widget, margin):
        sf = ctl.scroll
        y = sf.scroll_y + widget.screen_position_y - sf.screen_position_y - margin
        return max(0.0, min(float(sf.scroll_y_max), float(y)))

    def scroll_to(y, dur=0.7):
        anim["scroll"] = (t_now[0], float(ctl.scroll.scroll_y), float(y), dur)

    def to_widget(widget, margin=60):
        return lambda: scroll_to(scroll_target(widget, margin))

    def load(bag, view, t_rel=None):
        ctl.do_load(bag)
        ctl.set_view(view)
        if t_rel is not None:
            ctl.t = ctl.t0 + int(t_rel * 1e9)
            ctl._push_pose()
        log("demo: loaded", bag)

    def weather(name, hour=None):
        if hour is not None:
            ctl.hour_model.set_value(hour)
        ctl._set_weather(name)

    def select(cls, k=0):
        objs = [o for o in ctl.scene["objects"] if o["object_class"] == cls]
        if len(objs) > k:
            ctl._select(objs[k])

    def hour_sweep(t0, t1, h0, h1):
        anim["hour"] = (t0, t1, h0, h1)

    beats = [
        (6.4, to_widget(ctl.img_orig, 110)),                       # L2: the original photo next to the recording view
        (13.2, lambda: scroll_to(0.0)),                            # L3: views
        (13.6, lambda: ctl.set_view("over")),
        (15.0, lambda: ctl.set_view("top")),
        (16.3, lambda: ctl.set_view("left")),
        (17.4, lambda: ctl.set_view("right")),
        (18.2, lambda: (ctl.set_view("over"), to_widget(ctl.btn_gt, 70)())),
        (18.7, ctl.toggle_gt), (19.25, ctl.toggle_gt),             # boxes off / on
        (19.6, ctl.toggle_lidar), (21.0, ctl.toggle_lidar),        # LiDAR points on / off
        (21.1, lambda: scroll_to(0.0)),                            # L4: scenario switching
        (22.0, lambda: load("cap01b_gallery_props_18m_s00_yaw180_run01", "rec")),
        (24.5, lambda: load("cap02_row_sweep_3p_1_50_s15_x020.0m_run01", "over")),
        (25.9, lambda: load("s10_yaw_sweep_vehicles_s01_yaw045_run01", "over")),
        (27.2, lambda: load(S7, "over", t_rel=8.5)),
        (29.6, lambda: to_widget(ctl.btn_play, 70)()),             # L5: playback bar, state, object distances
        (35.2, lambda: to_widget(ctl.lbl_weather, 120)()),         # L6: weather + time of day
        (35.5, lambda: weather("흐림")), (36.2, lambda: weather("해무")), (36.9, lambda: weather("황사")),
        (37.6, lambda: weather("폭우")), (38.3, lambda: weather("폭풍")), (39.0, lambda: weather("새벽 안개")),
        (39.7, lambda: (weather("맑음", 7.0), hour_sweep(39.75, 41.2, 7.0, 18.5))),
        (41.3, lambda: weather("야간 + 조명")), (41.95, lambda: weather("야간 비 + 조명")),
        (42.6, lambda: weather("맑음", 12.0)),
        (42.8, lambda: to_widget(ctl.obj_stack, 70)()),            # L7: object close-up + physics check
        (43.0, lambda: select("truck_empty")),
        (45.4, lambda: select("person")),
        (46.9, lambda: (to_widget(ctl.lbl_phys, 70)(), ctl.check_physics())),
        (48.8, lambda: (ctl.set_view("rec"), scroll_to(float(ctl.scroll.scroll_y_max)))),   # L8: save / record / export
        (50.6, ctl.snapshot),
    ]

    t_now = [0.0]
    for _ in range(150):                                           # layout, translation and lighting settle
        yield
    tr.run()
    ctl.window.focus()
    ctl.set_view("rec")
    for _ in range(60):
        yield
    log("demo: recording", out)
    k, i = 0, 0
    while True:
        t = k / FPS; t_now[0] = t
        while i < len(beats) and beats[i][0] <= t:
            try:
                beats[i][1]()
            except Exception as e:  # noqa: BLE001 - keep the tour going
                log("demo beat failed at", beats[i][0], e)
            i += 1
        if "scroll" in anim:
            t0, y0, y1, dur = anim["scroll"]
            u = (t - t0) / dur
            ctl.scroll.scroll_y = y0 + (y1 - y0) * ease(u)
            if u >= 1:
                del anim["scroll"]
        if "hour" in anim:
            t0, t1, h0, h1 = anim["hour"]
            if t >= t0:
                ctl.hour_model.set_value(h0 + (h1 - h0) * ease((t - t0) / (t1 - t0)))
            if t >= t1:
                del anim["hour"]
        cap.capture_next_frame_swapchain(os.path.join(out, f"f_{k:05d}.png"))
        k += 1
        if t >= END:
            break
        yield
    for _ in range(90):                                            # let the last captures reach the disk
        yield
    log("demo: done,", k, "frames")
