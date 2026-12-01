"""Crane risk level from /lidar/objects frames (ROS-free).

Input: one parsed lidar-objects-v1 frame (lidar/object_messages.py) with the
motion / crane_boundary fields of lidar/object_motion.py. Nothing is
recomputed here: distance, closing speed and TTC are the published values.

Levels (development thresholds, NOT safety criteria):
    WARNING  valid TTC <= t_warn_s, or crane_boundary.distance_m <= d_warn_m
    CAUTION  valid TTC <= t_caution_s, or distance <= d_caution_m, or
             velocity uncertain (motion.valid false, or ttc_status
             velocity_unknown: also an unknown moving-crane velocity) and
             distance <= d_unknown_m
    NORMAL   none of the above
The distance is always crane_boundary.distance_m (object box to the crane
face), never the sensor distance distance_m.

Per object:
    - ttc_s is used only when ttc_status is "valid"; a null TTC is never 0
      or infinity. ttc_range_s (velocity-uncertainty range) is copied for
      diagnostics only; its lower end is NOT used for the level.
    - "excluded" (crane's own structure) never raises a level.
    - "inside_boundary" / "within_margin" have distance <= margin, so the
      distance rule makes them WARNING (distance <= d_warn_m).
    - track_id null (unconfirmed) objects: distance rules only (a TTC is
      ignored even if present), including the uncertain-velocity rule.
    - "not_world_frame", a frame with gravity_aligned false, or missing
      motion fields make the whole frame a FAULT (never NORMAL).

System level = highest object level. Representative ("dominant") object:
highest level, then shortest TTC (null last), then shortest distance, then
track_id. Level codes: NORMAL 0, CAUTION 1, WARNING 2, FAULT 3 (FAULT is a
development definition until the receiving system is agreed).

Hysteresis (stamp_ns = sensor time, so replay speed does not matter):
    raise  level k is entered after raise_frames_<k> consecutive frames whose
           raw level is >= k (defaults: WARNING 1 = immediately, CAUTION 2).
    lower  only when the "clear" level stays below the current level for
           clear_hold_s. The clear level uses thresholds widened by
           clear_margin_ttc_s / clear_margin_d_m and includes recent
           predicted tracks (since_update_s <= max_predicted_age_s), so an
           object hidden for a moment keeps the level but a predicted track
           never raises one.
    reset  stamp going backwards or a gap > max_gap_s (bag restart).
A FAULT frame does not change the hysteresis state.

Stale input (no frame for stale_input_s of WALL time) is decided by
InputWatchdog; the ROS node publishes fault_state("stale_input", ...).
"""

import math
from dataclasses import asdict, dataclass
from typing import List, Optional

SCHEMA = "crane-risk-v1"
LEVELS = ("NORMAL", "CAUTION", "WARNING")
NORMAL, CAUTION, WARNING = 0, 1, 2
FAULT = "FAULT"
FAULT_CODE = 3
LEVEL_CODES = {"NORMAL": 0, "CAUTION": 1, "WARNING": 2, FAULT: FAULT_CODE}
# Same set as lidar/object_motion.py TTC_STATUSES (checked by a test).
TTC_STATUSES = (
    "valid", "beyond_range", "not_approaching", "velocity_unknown",
    "inside_boundary", "within_margin", "excluded", "not_world_frame",
)
NOTE = ("development thresholds, not safety criteria; TTC is a first-order "
        "indicator (plane boundary, crane assumed static)")


@dataclass(frozen=True)
class RiskParams:
    """Risk thresholds (seconds, metres). Starting values, not safety limits."""

    t_warn_s: float = 3.0
    t_caution_s: float = 6.0
    d_warn_m: float = 2.0
    d_caution_m: float = 5.0
    d_unknown_m: float = 8.0
    raise_frames_warning: int = 1
    raise_frames_caution: int = 2
    clear_hold_s: float = 2.0
    clear_margin_ttc_s: float = 1.0
    clear_margin_d_m: float = 1.0
    max_predicted_age_s: float = 0.5
    stale_input_s: float = 0.5
    max_gap_s: float = 2.0
    world_frame: str = "world"

    def __post_init__(self):
        for name in ("t_warn_s", "t_caution_s", "d_warn_m", "d_caution_m",
                     "d_unknown_m", "clear_hold_s", "clear_margin_ttc_s",
                     "clear_margin_d_m", "max_predicted_age_s",
                     "stale_input_s", "max_gap_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        for name in ("stale_input_s", "max_gap_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.t_warn_s > self.t_caution_s:
            raise ValueError("t_warn_s must be <= t_caution_s")
        if self.d_warn_m > self.d_caution_m:
            raise ValueError("d_warn_m must be <= d_caution_m")
        for name in ("raise_frames_warning", "raise_frames_caution"):
            value = getattr(self, name)
            if int(value) != value or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")

    def raise_frames(self, level):
        return (self.raise_frames_warning if level == WARNING
                else self.raise_frames_caution)


@dataclass
class ObjectRisk:
    """Risk of one detected object or predicted track."""

    id: Optional[int]
    track_id: Optional[int]
    predicted: bool
    level: Optional[int]          # None: fault or excluded
    reasons: List[str]
    ttc_s: Optional[float]
    ttc_status: Optional[str]
    distance_m: Optional[float]   # crane_boundary.distance_m
    closing_speed_mps: Optional[float]
    motion_state: Optional[str]
    motion_reason: Optional[str]
    center_reference: Optional[list]
    ttc_range_s: Optional[list] = None   # diagnostics only, not used
    since_update_s: Optional[float] = None
    fault: Optional[str] = None
    excluded: bool = False
    clear_level: Optional[int] = None   # level with the widened thresholds

    def sort_key(self):
        inf = float("inf")
        return (-(self.level or 0),
                inf if self.ttc_s is None else self.ttc_s,
                inf if self.distance_m is None else self.distance_m,
                inf if self.track_id is None else self.track_id)

    def to_dict(self):
        data = {
            "id": self.id,
            "track_id": self.track_id,
            "predicted": self.predicted,
            "level": None if self.level is None else LEVELS[self.level],
            "reasons": list(self.reasons),
            "ttc_s": self.ttc_s,
            "ttc_status": self.ttc_status,
            "ttc_range_s": self.ttc_range_s,
            "distance_m": self.distance_m,
            "closing_speed_mps": self.closing_speed_mps,
            "motion_state": self.motion_state,
            "motion_reason": self.motion_reason,
            "center_reference": self.center_reference,
            "excluded": self.excluded,
        }
        if self.predicted:
            data["since_update_s"] = self.since_update_s
        if self.fault is not None:
            data["fault"] = self.fault
        return data


def rule_level(ttc, distance, uncertain, params, widen):
    tw, tc = params.t_warn_s, params.t_caution_s
    dw, dc, du = params.d_warn_m, params.d_caution_m, params.d_unknown_m
    if widen:
        tw += params.clear_margin_ttc_s
        tc += params.clear_margin_ttc_s
        dw += params.clear_margin_d_m
        dc += params.clear_margin_d_m
        du += params.clear_margin_d_m
    warn = []
    if ttc is not None and ttc <= tw:
        warn.append("ttc_le_t_warn")
    if distance <= dw:
        warn.append("distance_le_d_warn")
    if warn:
        return WARNING, warn
    caution = []
    if ttc is not None and ttc <= tc:
        caution.append("ttc_le_t_caution")
    if distance <= dc:
        caution.append("distance_le_d_caution")
    if uncertain and distance <= du:
        caution.append("velocity_uncertain_distance_le_d_unknown")
    if caution:
        return CAUTION, caution
    return NORMAL, []


def _make(base, **changes):
    return ObjectRisk(**{**base, **changes})


def evaluate_object(entry, params, predicted=False):
    """ObjectRisk of one /lidar/objects object or predicted_tracks entry."""
    motion = entry.get("motion")
    boundary = entry.get("crane_boundary")
    base = dict(
        id=None if predicted else entry.get("id"),
        track_id=entry.get("track_id"),
        predicted=predicted,
        level=None,
        reasons=[],
        ttc_s=None,
        ttc_status=None,
        distance_m=None,
        closing_speed_mps=None,
        motion_state=None,
        motion_reason=None,
        center_reference=entry.get("center_reference"),
        since_update_s=entry.get("since_update_s"),
    )
    if not isinstance(motion, dict) or not isinstance(boundary, dict):
        return _make(base, fault="missing_motion_fields")
    status = boundary.get("ttc_status")
    distance = boundary.get("distance_m")
    base.update(
        ttc_status=status,
        distance_m=distance,
        closing_speed_mps=boundary.get("closing_speed_mps"),
        motion_state=motion.get("state"),
        motion_reason=motion.get("reason"),
    )
    if status not in TTC_STATUSES:
        return _make(base, fault="unknown_ttc_status")
    if status == "not_world_frame":
        return _make(base, fault="not_world_frame")
    if status == "excluded":
        return _make(base, reasons=["excluded"], excluded=True)
    if distance is None or not math.isfinite(distance):
        return _make(base, fault="missing_distance")
    ttc = boundary.get("ttc_s") if status == "valid" else None
    if ttc is not None and not math.isfinite(ttc):
        return _make(base, fault="invalid_ttc")
    if status == "valid":
        base["ttc_range_s"] = boundary.get("ttc_range_s")
    if entry.get("track_id") is None:
        ttc = None   # unconfirmed object: distance rules only
    # velocity_unknown also covers a valid object velocity with an unknown
    # crane velocity (moving crane, first scan / TF gap): no TTC either way.
    uncertain = (not motion.get("valid", False)
                 or status == "velocity_unknown")
    level, reasons = rule_level(ttc, distance, uncertain, params,
                                        widen=False)
    clear, _ = rule_level(ttc, distance, uncertain, params,
                                  widen=True)
    return _make(base, ttc_s=ttc, level=level, reasons=reasons,
                      clear_level=clear)


class RiskAssessor:
    """Frame-by-frame risk level with hysteresis."""

    def __init__(self, params=None):
        self.params = params or RiskParams()
        self.resets = 0
        self.reset()

    def reset(self):
        self.level = NORMAL
        self.level_since_ns = None
        self.raise_counts = {CAUTION: 0, WARNING: 0}
        self.clear_since_ns = None
        self.last_stamp_ns = None

    # ---- output helpers -------------------------------------------------
    def _base(self, stamp_ns):
        return {
            "schema": SCHEMA,
            "stamp_ns": stamp_ns,
            "source": "lidar",
        }

    def thresholds(self):
        return asdict(self.params)

    def fault_state(self, reason, stamp_ns, detail=None, objects=()):
        """FAULT message; the hysteresis state is kept, not changed."""
        data = self._base(stamp_ns)
        data.update({
            "level": FAULT,
            "level_code": FAULT_CODE,
            "fault": {"reason": reason, "detail": detail},
            "reasons": [f"fault_{reason}"],
            "dominant": None,
            "objects": [obj.to_dict() for obj in objects],
            "predicted_tracks": [],
            "hysteresis": self._hysteresis(None, None, "fault"),
            "counts": {"objects": len(objects)},
            "thresholds": self.thresholds(),
            "note": NOTE,
        })
        return data

    def _hysteresis(self, raw, clear, transition):
        return {
            "raw_level": None if raw is None else LEVELS[raw],
            "clear_level": None if clear is None else LEVELS[clear],
            "held_level": LEVELS[self.level],
            "level_since_ns": self.level_since_ns,
            "clear_pending_since_ns": self.clear_since_ns,
            "transition": transition,
        }

    # ---- main entry -----------------------------------------------------
    def assess(self, frame):
        """State dict (crane-risk-v1) of one parsed /lidar/objects frame."""
        p = self.params
        stamp = int(frame["stamp_ns"])
        if self.last_stamp_ns is not None and (
                stamp < self.last_stamp_ns
                or stamp - self.last_stamp_ns > p.max_gap_s * 1e9):
            self.reset()
            self.resets += 1
        self.last_stamp_ns = stamp

        objects = [evaluate_object(o, p) for o in frame.get("objects", [])]
        predicted = [evaluate_object(t, p, predicted=True)
                     for t in frame.get("predicted_tracks", [])]

        fault = None
        if "crane_boundary_model" not in frame:
            fault = ("missing_motion_fields",
                     "object node motion/TTC disabled (motion.enabled)")
        elif not frame.get("gravity_aligned", False) or (
                frame.get("reference_frame") != p.world_frame):
            fault = ("not_world_frame",
                     f"reference_frame={frame.get('reference_frame')}, "
                     f"gravity_aligned={frame.get('gravity_aligned')}")
        else:
            bad = [o for o in objects + predicted if o.fault is not None]
            if bad:
                fault = (bad[0].fault, f"{len(bad)} object(s)")
        if fault is not None:
            return self.fault_state(fault[0], stamp, fault[1], objects)

        active = [o for o in objects if not o.excluded]
        recent = [t for t in predicted if not t.excluded
                  and t.since_update_s is not None
                  and t.since_update_s <= p.max_predicted_age_s]
        raw = max((o.level for o in active), default=NORMAL)
        clear = max((o.clear_level for o in active + recent),
                    default=NORMAL)

        transition = self._update(stamp, raw, clear)

        # Dominant: measured objects; predicted ones only when they are
        # what holds the level above every measured object.
        candidates = list(active)
        if self.level > raw:
            candidates += recent
        candidates.sort(key=ObjectRisk.sort_key)
        dominant = candidates[0] if candidates else None

        reasons = []
        if dominant is not None and dominant.level == self.level:
            reasons += dominant.reasons
        if self.level > raw:
            reasons.append("hold_clear_pending")
            if any(t.clear_level is not None and t.clear_level >= self.level
                   for t in recent):
                reasons.append("hold_predicted_track")
        if not reasons and self.level == NORMAL:
            reasons.append("no_condition_met")

        recent_ids = {id(t) for t in recent}
        data = self._base(stamp)
        data.update({
            "level": LEVELS[self.level],
            "level_code": self.level,
            "fault": None,
            "reasons": reasons,
            "dominant": None if dominant is None else dominant.to_dict(),
            "objects": [o.to_dict() for o in objects],
            "predicted_tracks": [
                dict(t.to_dict(), used=id(t) in recent_ids)
                for t in predicted],
            "hysteresis": self._hysteresis(raw, clear, transition),
            "counts": {
                "objects": len(objects),
                "excluded": len(objects) - len(active),
                "caution": sum(o.level == CAUTION for o in active),
                "warning": sum(o.level == WARNING for o in active),
                "predicted_used": len(recent),
            },
            "thresholds": self.thresholds(),
            "note": NOTE,
        })
        return data

    def _update(self, stamp, raw, clear):
        p = self.params
        if self.level_since_ns is None:
            self.level_since_ns = stamp
        for k in (CAUTION, WARNING):
            self.raise_counts[k] = self.raise_counts[k] + 1 if raw >= k else 0
        up = max((k for k in (CAUTION, WARNING)
                  if self.raise_counts[k] >= p.raise_frames(k)),
                 default=NORMAL)
        if up > self.level:
            self.level = up
            self.level_since_ns = stamp
            self.clear_since_ns = None
            return "raised"
        if clear < self.level:
            if self.clear_since_ns is None:
                self.clear_since_ns = stamp
            if stamp - self.clear_since_ns >= p.clear_hold_s * 1e9:
                self.level = max(clear, raw)
                self.level_since_ns = stamp
                self.clear_since_ns = None
                return "lowered"
            return "clear_pending"
        self.clear_since_ns = None
        return "steady"


class InputWatchdog:
    """Wall-clock input supervision (ROS-free; the node passes the time).

    check(now) returns None while input is fresh, else "no_input" (nothing
    received since start) or "stale_input", at most once per period_s.
    """

    def __init__(self, stale_s, period_s, start):
        if stale_s <= 0 or period_s <= 0:
            raise ValueError("stale_s and period_s must be > 0")
        self.stale_s = float(stale_s)
        self.period_s = float(period_s)
        self.start = float(start)
        self.last_rx = None
        self.last_fault = None

    def received(self, now):
        self.last_rx = float(now)
        self.last_fault = None

    def since_input(self, now):
        return float(now) - (self.start if self.last_rx is None
                             else self.last_rx)

    def check(self, now):
        if self.since_input(now) < self.stale_s:
            return None
        if (self.last_fault is not None
                and now - self.last_fault < self.period_s):
            return None
        self.last_fault = float(now)
        return "no_input" if self.last_rx is None else "stale_input"
