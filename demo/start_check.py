"""Start-of-playback check for the demo window (no ROS, no Qt).

Why: once in about 17 window runs of the real near-pass bag (2026-12-06
22:52) the first 15 scans (1.5 s) never reached the LiDAR nodes and the
first output was a not_world_frame FAULT: most likely a rare, ~1.6 s DDS
discovery delay between the bag player and the launch's nodes (the
player's /livox/points is reliable + volatile, so scans sent before the
match are gone). It did not come back in 15 later runs, also with the same
conditions. The player now waits 2 s after creating its publishers
(ros2 bag play -d 2), and this check tells the presenter when the start
was still lost, so the scene can be restarted.

StartCheck(first_ns).feed(state) -> new notices (Korean text) for one
/risk/state message:
  - the first state with a sensor stamp is more than gap_s after the bag's
    first LiDAR stamp: "시작 n초 누락, 다시 시작을 권함"
    (normal runs: 0-0.37 s, 1st/2nd dataset and real data, 2026-12-06)
  - a not_world_frame FAULT within tf_window_s (sensor time) of that first
    state: "시작 직후 좌표 변환(TF) 없음, 다시 시작을 권함"
Each notice is given at most once per run (a bag loop does not repeat it).
"""

GAP_S = 0.5
TF_WINDOW_S = 2.0


class StartCheck:

    def __init__(self, first_ns, gap_s=GAP_S, tf_window_s=TF_WINDOW_S):
        self.first_ns = int(first_ns)
        self.gap_s = float(gap_s)
        self.tf_window_ns = int(tf_window_s * 1e9)
        self.first_stamp = None
        self.gap_s_found = None
        self.tf_reported = False

    def feed(self, state):
        stamp = state.get("stamp_ns")
        if stamp is None:      # no_input: nothing received yet
            return []
        stamp = int(stamp)
        notices = []
        if self.first_stamp is None:
            self.first_stamp = stamp
            gap = (stamp - self.first_ns) / 1e9
            if gap > self.gap_s:
                self.gap_s_found = gap
                notices.append(f"시작 {gap:.1f}초 누락, 다시 시작을 권함")
        if stamp - self.first_stamp > self.tf_window_ns:
            self.tf_reported = True    # start window over (also for loops)
        reason = (state.get("fault") or {}).get("reason")
        if (reason == "not_world_frame" and not self.tf_reported
                and stamp >= self.first_stamp):
            self.tf_reported = True
            notices.append("시작 직후 좌표 변환(TF) 없음, 다시 시작을 권함")
        return notices
