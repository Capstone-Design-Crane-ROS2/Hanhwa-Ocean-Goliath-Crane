"""Multi-object tracking: keeps one ID per physical object across frames.

ROS-free, like object_estimator.py. Input per frame is the objects' world
positions (LidarObject.center_reference) and the frame stamp; output is a
track ID per object. The frame-local LidarObject.id is not changed.

Model:
    State [x, y, z, vx, vy, vz] in the reference (world) frame, constant
    velocity with white-noise acceleration. Prediction uses the real stamp
    difference of consecutive frames, never a fixed period: the bag records
    about 12 Hz of sensor time, plays back slower, and frames can be dropped.
Association:
    Hungarian assignment (scipy.optimize.linear_sum_assignment) on the
    negative log-likelihood d^2 + ln|S|, gated by chi-square on d^2 and by a
    maximum horizontal distance from the predicted position.
Lifecycle:
    A new track is tentative and gets confirmed after min_hits updates. Only
    confirmed tracks give out IDs. A track that is not detected keeps being
    predicted ("coasting") and can take its detection back within
    max_coast_s (tentative: tentative_coast_s); after that it is deleted.
    IDs are never reused.
Resets:
    All tracks are dropped when the stamp goes backwards (bag restart), when
    the gap exceeds max_gap_s, or when the reference frame changes (e.g. TF
    lost: positions are then in the cloud frame and not comparable).
State access (read-only, for velocity/TTC in object_motion.py):
    After update(), last_tracks[k] is the Track (tentative or confirmed)
    that detection k was assigned to, and coasting_tracks() lists the
    confirmed tracks that were only predicted in this frame. Track exposes
    velocity, its covariance, age and the last innovation (nis).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


# chi-square, 3 degrees of freedom, 99 %.
CHI2_3DOF_99 = 11.345

_H = np.hstack([np.eye(3), np.zeros((3, 3))])
_INFEASIBLE = 1e9


@dataclass(frozen=True)
class TrackerParams:
    """Tracker parameters (metres, seconds)."""

    accel_std: float = 2.0         # process noise, white acceleration
    meas_std_xy: float = 0.3       # measured center, horizontal
    meas_std_z: float = 0.5        # measured center, vertical
    init_vel_std: float = 3.0      # velocity uncertainty of a new track
    gate_chi2: float = CHI2_3DOF_99
    max_gate_distance: float = 3.0  # horizontal, from the prediction
    min_hits: int = 3
    max_coast_s: float = 1.5       # confirmed track kept without detection
    tentative_coast_s: float = 0.2
    max_gap_s: float = 2.0         # larger stamp gap resets all tracks
    # Merge-aware coasting (needs boxes in update()): a confirmed track that
    # gets no detection while its predicted center lies inside the box
    # (+ margin) of a detection matched to another confirmed track is
    # hidden in that cluster (e.g. two people merged), not lost. It follows
    # that host and is kept up to merge_coast_s from its own last
    # detection, so it gets its ID back when the cluster splits. Without a
    # host (plain occlusion) the max_coast_s rule applies. 0 = off.
    merge_coast_s: float = 4.0
    merge_margin_m: float = 0.3
    # When a hidden track is measured again, its velocity is set back to its
    # own velocity from just before it was hidden (not the host's, which it
    # followed while hidden) with velocity uncertainty init_vel_std, so it
    # is re-estimated from its own measurements (False: keep the host's).
    merge_return_restore_velocity: bool = True
    # Optional (0 = off): a matched detection whose longer box side changed
    # by ds <= size_change_noise_max_m since the track's previous box gets
    # (ds / 2)^2 extra horizontal measurement variance in that update (the
    # centre may have moved by up to ds / 2 because of the shape change).
    # Needs boxes in update(). Pairs with MotionParams.size_change_noise_
    # max_m (same value), which then does not hold the velocity for it.
    size_change_noise_max_m: float = 0.0

    def __post_init__(self):
        positive = ("accel_std", "meas_std_xy", "meas_std_z",
                    "init_vel_std", "gate_chi2", "max_gate_distance",
                    "max_gap_s")
        for name in positive:
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and > 0")
        for name in ("max_coast_s", "tentative_coast_s", "merge_coast_s",
                     "merge_margin_m", "size_change_noise_max_m"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if int(self.min_hits) != self.min_hits or self.min_hits < 1:
            raise ValueError("min_hits must be an integer >= 1")


class Track:
    """One tracked object. State and covariance in the reference frame."""

    def __init__(self, track_id, position, stamp_ns, params):
        self.id = track_id
        self.x = np.concatenate([np.asarray(position, np.float64),
                                 np.zeros(3)])
        self.P = np.diag(np.concatenate([
            _meas_var(params), np.full(3, params.init_vel_std ** 2),
        ]))
        self.hits = 1
        self.confirmed = params.min_hits <= 1
        self.first_stamp_ns = stamp_ns
        self.last_update_ns = stamp_ns
        # Normalized innovation squared of the last update (d^2 of y).
        self.nis = 0.0

    @property
    def position(self):
        return self.x[:3].copy()

    @property
    def velocity(self):
        return self.x[3:].copy()

    @property
    def velocity_covariance(self):
        """(3, 3) covariance of velocity, in the reference frame."""
        return self.P[3:, 3:].copy()

    def age_s(self, stamp_ns):
        """Time since the track was created, at stamp_ns."""
        return (int(stamp_ns) - self.first_stamp_ns) * 1e-9

    def since_update_s(self, stamp_ns):
        """Time since the last measurement update, at stamp_ns."""
        return (int(stamp_ns) - self.last_update_ns) * 1e-9

    def predict(self, dt, accel_std):
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        # Discrete white-noise acceleration, per axis.
        q = accel_std ** 2
        Q = np.zeros((6, 6))
        Q[:3, :3] = np.eye(3) * (dt ** 4 / 4) * q
        Q[:3, 3:] = Q[3:, :3] = np.eye(3) * (dt ** 3 / 2) * q
        Q[3:, 3:] = np.eye(3) * (dt ** 2) * q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation(self, measurement, R):
        y = np.asarray(measurement, np.float64) - self.x[:3]
        S = self.P[:3, :3] + R
        return y, S

    def update(self, measurement, R, stamp_ns, min_hits):
        y, S = self.innovation(measurement, R)
        S_inv = np.linalg.inv(S)
        self.nis = float(y @ S_inv @ y)
        K = self.P @ _H.T @ S_inv
        self.x = self.x + K @ y
        # Joseph form keeps P symmetric positive definite.
        I_KH = np.eye(6) - K @ _H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.hits += 1
        self.last_update_ns = stamp_ns
        if self.hits >= min_hits:
            self.confirmed = True


def _meas_var(params):
    return np.array([params.meas_std_xy ** 2] * 2 + [params.meas_std_z ** 2])


class ObjectTracker:
    """Assigns persistent track IDs to per-frame object positions."""

    def __init__(self, params=None):
        self.params = params or TrackerParams()
        self.tracks: Dict[int, Track] = {}
        self.next_id = 0
        self.last_stamp_ns: Optional[int] = None
        self.reference_frame: Optional[str] = None
        self.resets = 0
        # Track of each detection of the last update (None: none).
        self.last_tracks: List[Optional[Track]] = []
        # Hidden (merged) tracks: track id -> (host track id, offset xyz).
        self.merged: Dict[int, tuple] = {}
        self.merge_events = 0
        # Tracks measured again this update after being hidden.
        self.returned = set()
        self._pre_merge_velocity: Dict[int, np.ndarray] = {}
        self._last_side: Dict[int, np.ndarray] = {}

    def reset(self):
        """Drops all tracks. IDs keep counting up, so none is reused."""
        if self.tracks:
            self.resets += 1
        self.tracks = {}
        self.merged = {}
        self.returned = set()
        self._pre_merge_velocity = {}
        self._last_side = {}
        self.last_stamp_ns = None

    @property
    def confirmed_tracks(self):
        return [t for t in self.tracks.values() if t.confirmed]

    def coasting_tracks(self):
        """Confirmed tracks not measured in the last update (predicted)."""
        if self.last_stamp_ns is None:
            return []
        return [t for t in self.tracks.values()
                if t.confirmed and t.last_update_ns != self.last_stamp_ns]

    def update(self, stamp_ns, positions, reference_frame="", boxes=None):
        """Processes one frame.

        Args:
            stamp_ns: Frame stamp in nanoseconds (sensor time).
            positions: (N, 3) object positions in the reference frame.
            reference_frame: Frame of the positions; a change resets.
            boxes: optional N (bbox_min, bbox_max) pairs in the same frame;
                enables merge-aware coasting (TrackerParams.merge_coast_s).

        Returns:
            List of N entries: the confirmed track ID of each object, or
            None for objects whose track is not confirmed yet.
        """
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        stamp_ns = int(stamp_ns)
        if reference_frame != self.reference_frame:
            self.reset()
            self.reference_frame = reference_frame

        if self.last_stamp_ns is not None:
            dt = (stamp_ns - self.last_stamp_ns) * 1e-9
            if dt < 0 or dt > self.params.max_gap_s:
                self.reset()
            elif dt > 0:
                for track in self.tracks.values():
                    track.predict(dt, self.params.accel_std)
        self.last_stamp_ns = stamp_ns

        R = np.diag(_meas_var(self.params))
        track_list = list(self.tracks.values())
        pairs = self._associate(track_list, positions, R)

        result: List[Optional[int]] = [None] * len(positions)
        assigned: List[Optional[Track]] = [None] * len(positions)
        matched_tracks = set()
        with_boxes = boxes is not None and len(boxes) == len(positions)
        self.returned = set()
        for t_index, d_index in pairs:
            track = track_list[t_index]
            assigned[d_index] = track
            R_update = R
            if with_boxes:
                lo, hi = boxes[d_index]
                side = (np.asarray(hi, np.float64)
                        - np.asarray(lo, np.float64))[:2]
                previous = self._last_side.get(track.id)
                limit = self.params.size_change_noise_max_m
                if limit > 0 and previous is not None:
                    change = float(np.max(np.abs(side - previous)))
                    if change <= limit:
                        extra = (change / 2.0) ** 2
                        R_update = R + np.diag([extra, extra, 0.0])
                self._last_side[track.id] = side
            if track.id in self.merged:
                self.returned.add(track.id)
                velocity = self._pre_merge_velocity.pop(track.id, None)
                if (self.params.merge_return_restore_velocity
                        and velocity is not None):
                    track.x[3:] = velocity
                    track.P[3:, :3] = 0.0
                    track.P[:3, 3:] = 0.0
                    track.P[3:, 3:] = (np.eye(3)
                                       * self.params.init_vel_std ** 2)
            track.update(positions[d_index], R_update, stamp_ns,
                         self.params.min_hits)
            matched_tracks.add(track.id)
            self.merged.pop(track.id, None)
            if track.confirmed:
                result[d_index] = track.id

        merge_on = (self.params.merge_coast_s > 0 and boxes is not None
                    and len(boxes) == len(positions))
        hosts = {d: track_list[t] for t, d in pairs
                 if track_list[t].confirmed} if merge_on else {}
        for track in track_list:
            if track.id in matched_tracks:
                continue
            missing_s = (stamp_ns - track.last_update_ns) * 1e-9
            if (track.confirmed and hosts
                    and missing_s <= self.params.merge_coast_s
                    and self._follow_host(track, hosts, boxes)):
                continue
            self.merged.pop(track.id, None)
            limit = (self.params.max_coast_s if track.confirmed
                     else self.params.tentative_coast_s)
            if missing_s > limit:
                del self.tracks[track.id]
                self._pre_merge_velocity.pop(track.id, None)
                self._last_side.pop(track.id, None)

        matched_detections = {d for _, d in pairs}
        for d_index in range(len(positions)):
            if d_index in matched_detections:
                continue
            track = Track(self.next_id, positions[d_index], stamp_ns,
                          self.params)
            self.tracks[track.id] = track
            if with_boxes:
                lo, hi = boxes[d_index]
                self._last_side[track.id] = (np.asarray(hi, np.float64)
                                             - np.asarray(lo, np.float64))[:2]
            self.next_id += 1
            assigned[d_index] = track
            if track.confirmed:
                result[d_index] = track.id
        self.last_tracks = assigned
        return result

    def _follow_host(self, track, hosts, boxes):
        """Keeps an undetected track inside a host cluster; True if hidden.

        hosts: detection index -> confirmed track matched to it this frame.
        A track already hidden stays with the same host. While hidden it
        moves with the host (frozen offset, host velocity, host position
        covariance + offset uncertainty), so its gate does not grow.
        """
        previous = self.merged.get(track.id)
        margin = self.params.merge_margin_m
        p = track.x[:3]
        for d_index, host in hosts.items():
            if host.id == track.id or (previous is not None
                                       and host.id != previous[0]):
                continue
            lo, hi = boxes[d_index]
            if not (lo[0] - margin <= p[0] <= hi[0] + margin
                    and lo[1] - margin <= p[1] <= hi[1] + margin):
                continue
            if previous is None:
                self._pre_merge_velocity[track.id] = track.x[3:].copy()
                self.merged[track.id] = (host.id, p - host.x[:3])
                self.merge_events += 1
            offset = self.merged[track.id][1]
            track.x[:3] = host.x[:3] + offset
            track.x[3:] = host.x[3:]
            track.P = host.P.copy()
            track.P[:3, :3] += np.eye(3) * self.params.meas_std_xy ** 2
            return True
        return False

    def _associate(self, tracks, positions, R):
        """(track index, detection index) pairs inside the gates."""
        if not tracks or not len(positions):
            return []
        cost = np.full((len(tracks), len(positions)), _INFEASIBLE)
        for i, track in enumerate(tracks):
            S = track.P[:3, :3] + R
            S_inv = np.linalg.inv(S)
            log_det = np.linalg.slogdet(S)[1]
            y = positions - track.x[:3]
            d2 = np.einsum("ni,ij,nj->n", y, S_inv, y)
            horizontal = np.linalg.norm(y[:, :2], axis=1)
            ok = ((d2 <= self.params.gate_chi2)
                  & (horizontal <= self.params.max_gate_distance))
            cost[i, ok] = d2[ok] + log_det
        rows, cols = linear_sum_assignment(cost)
        return [
            (int(r), int(c)) for r, c in zip(rows, cols)
            if cost[r, c] < _INFEASIBLE
        ]
