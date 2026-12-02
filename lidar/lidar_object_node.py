#!/usr/bin/env python3
"""ROS2 LiDAR-only object estimation node.

Input:  /lidar/points_preprocessed   PointCloud2
Output: /lidar/objects               String JSON, one per input frame
        /lidar/objects/markers       MarkerArray for RViz2
        /lidar/objects/points        PointCloud2 with an object_id field

Objects are tracked across frames (object_tracker.py, enabled by default):
each JSON object gets a track_id that stays the same for one physical
object, and markers keep their color per track. The frame-local id and the
object_id field of the points cloud are unchanged.
tracker.enabled:=false restores the untracked output exactly.

Velocity and crane-face TTC (object_motion.py, crane_boundary.py, enabled
with tracking by default): each object gets "motion" (Kalman velocity with
a validity state) and "crane_boundary" (box distance to the crane face
plane, closing speed, TTC or the reason there is none); the top level gets
"motion_model", "crane_boundary_model" and "predicted_tracks" (confirmed
tracks not detected in this frame, predicted only). The TTC is a
first-order approach-risk indicator: plane boundary, crane assumed static.
motion.enabled:=false restores the tracking-only output exactly.

All outputs reuse the input header (stamp, frame_id). Every input frame gets
outputs, also when empty or when processing fails, so a consumer can detect
a real drop by a missing stamp.

The world -> cloud TF makes boxes level and enables the height band. If it
is missing, boxes fall back to the cloud frame (gravity_aligned=false), and
the height band is not applied.

Run:
    python3 lidar/lidar_object_node.py
    python3 lidar/lidar_object_node.py --ros-args -p cluster.tolerance:=0.5
"""

import math
import time

import numpy as np
import rclpy
import tf2_ros

from rcl_interfaces.msg import SetParametersResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

from cluster_extractor import (
    ClusterParams,
    EuclideanClusterExtractor,
    FragmentMergeParams,
    PersonSplitParams,
    VerticalRejoinParams,
    merge_elevated_fragments,
    rejoin_vertical_fragments,
    split_merged_people,
)
from lidar_voxel_node import cloud_to_xyz
from object_estimator import (
    EstimatorParams,
    IDENTITY_POSE,
    ObjectFrame,
    ReferencePose,
    estimate_objects,
    height_band_mask,
)
from crane_boundary import (
    CraneMotionEstimator,
    CraneMotionParams,
    CraneMount,
    CraneState,
    PlaneBoundary,
    Pose2D,
    yaw_of_quaternion,
    zones_from_flat,
)
from object_messages import frame_to_json, frame_to_markers, labeled_cloud
from object_motion import (
    MotionEstimator,
    MotionParams,
    TtcParams,
    assess_boundary,
    model_info,
    motion_to_dict,
    risk_to_dict,
    validity_preset,
)
from object_tracker import ObjectTracker, TrackerParams


# Height band above ground: keeps the tallest GT object (9.19 m) and drops
# roofs and upper walls, about half of the points on the S2/S4/S7 scenes.
DEFAULT_CROP_MIN_HEIGHT = -1.0
DEFAULT_CROP_MAX_HEIGHT = 10.0

TRACKER_PARAMS = (
    "accel_std", "meas_std_xy", "meas_std_z", "init_vel_std", "gate_chi2",
    "max_gate_distance", "min_hits", "max_coast_s", "tentative_coast_s",
    "max_gap_s", "merge_coast_s", "merge_margin_m",
)

# Set from the velocity.* parameters below (one switch drives the tracker
# and the motion estimator together), not declared as motion.* themselves.
VELOCITY_DERIVED = ("size_change_noise_max_m", "reset_size_on_merge_return")
MOTION_PARAMS = tuple(name for name in MotionParams.__dataclass_fields__
                      if name not in VELOCITY_DERIVED)
TTC_PARAMS = tuple(TtcParams.__dataclass_fields__)
MOTION_INT_PARAMS = ("min_hits", "point_jump_min", "transient_min_samples")
MOTION_BOOL_PARAMS = ("shape_change_trend",)
CRANE_MOTION_PARAMS = tuple(CraneMotionParams.__dataclass_fields__)

# Crane contact face of the dataset (gt.json eval_frame, face "C": world x
# = ox, outward +x). Scenario values, not a crane specification: set them
# for the real crane.
DEFAULT_FACE_POINT = (398.884, 0.052)
DEFAULT_FACE_NORMAL = (1.0, 0.0)
# Crane's own structure seen by the LiDAR in every bag: clusters 2-8 m
# behind the face at 6-9 m height (incl. a 2.6 x 4.1 x 1.1 m part 2.7 m from
# the sensor). Objects centered here are "excluded", not intrusions.
# World [x0, y0, z0, x1, y1, z1]; dataset-derived like the face.
DEFAULT_EXCLUSION_BOXES = [388.884, -35.0, 4.5, 398.884, 35.0, 12.0]
# Moving crane (crane.motion_source "tf"): the face / exclusion values above
# hold while the crane frame (default: the cloud frame = the LiDAR on the
# crane) is at crane.reference_pose [x, y, yaw_deg]; each scan moves them
# with the TF at the scan stamp and the crane velocity comes from those
# poses. "static" (default) keeps the fixed world values and
# crane.velocity_x/y, exactly as before.
CRANE_MOTION_SOURCES = ("static", "tf")
TF_LOOKUP_TIMES = ("stamp", "latest")

STARTUP_ONLY = (
    "input_topic", "output_topic", "marker_topic", "points_topic",
    "world_frame", "ground_z_world",
)


def _non_negative(value, name):
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0")
    return value


def stamp_to_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class LidarObjectNode(Node):
    def __init__(self):
        super().__init__("lidar_object_node")

        input_topic = self.declare_parameter(
            "input_topic", "/lidar/points_preprocessed"
        ).value
        output_topic = self.declare_parameter(
            "output_topic", "/lidar/objects"
        ).value
        marker_topic = self.declare_parameter(
            "marker_topic", "/lidar/objects/markers"
        ).value
        points_topic = self.declare_parameter(
            "points_topic", "/lidar/objects/points"
        ).value
        self.world_frame = self.declare_parameter(
            "world_frame", "world"
        ).value
        self.ground_z = float(self.declare_parameter(
            "ground_z_world", 0.0
        ).value)

        self.declare_parameter(
            "cluster.tolerance", ClusterParams.tolerance
        )
        self.declare_parameter(
            "cluster.min_points", ClusterParams.min_points
        )
        self.declare_parameter(
            "cluster.max_points", ClusterParams.max_points
        )
        self.declare_parameter(
            "estimate.center_method", EstimatorParams.center_method
        )
        self.declare_parameter(
            "estimate.max_footprint", EstimatorParams.max_footprint
        )
        self.declare_parameter(
            "estimate.max_height", EstimatorParams.max_height
        )
        # Optional elevated-fragment merge (roofs / booms above a vehicle),
        # off by default; see cluster_extractor.FragmentMergeParams.
        self.declare_parameter("cluster.merge_elevated_fragments", False)
        # Person-shaped corrections after clustering (on by default): rejoin
        # a body split vertically, split a cluster of adjacent people. See
        # cluster_extractor.VerticalRejoinParams / PersonSplitParams.
        self.declare_parameter("cluster.rejoin_vertical_fragments", True)
        self.declare_parameter("cluster.split_merged_people", True)
        self.declare_parameter("cluster.fragment_min_elevation_m",
                               FragmentMergeParams.min_elevation_m)
        self.declare_parameter("crop.min_height", DEFAULT_CROP_MIN_HEIGHT)
        self.declare_parameter("crop.max_height", DEFAULT_CROP_MAX_HEIGHT)
        self.declare_parameter("marker.show_labels", True)
        self.declare_parameter("tracker.enabled", True)
        for name in TRACKER_PARAMS:
            self.declare_parameter(
                f"tracker.{name}", getattr(TrackerParams, name)
            )
        self.declare_parameter("motion.enabled", True)
        # Velocity options (independent switches):
        #   restore_on_merge_return (default on): a track coming back from
        #     merge-aware coasting gets its own pre-merge velocity back
        #     (re-estimated, not the host's) and its size is not compared
        #     with the pre-merge size.
        #   size_change_noise (default off): a box size change <= max_m is
        #     taken as extra measurement noise instead of a 1 s shape_jump
        #     velocity hold.
        self.declare_parameter("velocity.restore_on_merge_return", True)
        self.declare_parameter("velocity.size_change_noise", False)
        self.declare_parameter("velocity.size_change_noise_max_m", 1.0)
        # "v0" (default): current validity rules. "v4": optional candidate
        # (footprint trend + transient hold), see object_motion.py.
        self.declare_parameter("motion.validity_preset", "v0")
        for name in MOTION_PARAMS:
            self.declare_parameter(
                f"motion.{name}", getattr(MotionParams, name)
            )
        for name in TTC_PARAMS:
            self.declare_parameter(f"ttc.{name}", getattr(TtcParams, name))
        self.declare_parameter("crane.face_point_x", DEFAULT_FACE_POINT[0])
        self.declare_parameter("crane.face_point_y", DEFAULT_FACE_POINT[1])
        self.declare_parameter("crane.face_normal_x", DEFAULT_FACE_NORMAL[0])
        self.declare_parameter("crane.face_normal_y", DEFAULT_FACE_NORMAL[1])
        self.declare_parameter("crane.velocity_x", 0.0)
        self.declare_parameter("crane.velocity_y", 0.0)
        self.declare_parameter("crane.motion_source", "static")
        self.declare_parameter("crane.frame_id", "")
        self.declare_parameter("crane.reference_pose", [0.0, 0.0, 0.0])
        for name in CRANE_MOTION_PARAMS:
            self.declare_parameter(f"crane.velocity_{name}",
                                   getattr(CraneMotionParams, name))
        self.declare_parameter("tf.lookup_time", "stamp")
        self.declare_parameter("tf.max_latest_age_s", 0.1)
        self.declare_parameter("crane.exclusion_enabled", True)
        self.declare_parameter("crane.exclusion_boxes",
                               DEFAULT_EXCLUSION_BOXES)
        self.declare_parameter("marker.show_motion", True)
        self.declare_parameter("marker.velocity_arrow_s", 1.0)

        self.tracker = None
        self.motion = None
        self._apply_settings(self._read_settings())
        self.add_on_set_parameters_callback(self._on_set_parameters)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # RELIABLE: large PointCloud2 samples are lost over DDS with
        # BEST_EFFORT. Upstream ground publisher is RELIABLE.
        # Depth 20: this node takes ~13 ms per scan (upstream stages 1-2 ms),
        # so a burst of scans queues here first. The real S08 bag starts with
        # 10 scans recorded within 12 ms (up to 7 waiting at once); depth 5
        # overwrote 2 of them. A burst drains at ~13 ms/scan, so the extra
        # depth only adds delay during a burst, not in steady 10 Hz input.
        sub_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        pub_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        self.subscription = self.create_subscription(
            PointCloud2, input_topic, self.callback, sub_qos,
        )
        self.object_publisher = self.create_publisher(
            String, output_topic, pub_qos,
        )
        self.marker_publisher = self.create_publisher(
            MarkerArray, marker_topic, pub_qos,
        )
        self.points_publisher = self.create_publisher(
            PointCloud2, points_topic, pub_qos,
        )

        self.received = 0
        self.published = 0
        self.failed = 0
        self.no_tf_frames = 0
        self.fragment_merges = 0
        self.vertical_rejoins = 0
        self.person_splits = 0
        self.total_objects = 0
        self.total_rejected = 0
        self.cluster_ms = []
        self.estimate_ms = []
        self.track_ms = []
        self.motion_ms = []
        self.total_ms = []
        self.ttc_status = {}
        self.motion_states = {}
        self.tf_counts = {"latest_fallback": 0, "too_old": 0}

        self.get_logger().info(
            f"Object node started: {input_topic} -> {output_topic}, "
            f"{marker_topic}, {points_topic}; {self._settings_text()}"
        )

    def _read_settings(self, overrides=None):
        """Validated settings from parameters plus pending overrides."""
        overrides = overrides or {}

        def value(name):
            if name in overrides:
                return overrides[name]
            return self.get_parameter(name).value

        crop_min = float(value("crop.min_height"))
        crop_max = float(value("crop.max_height"))
        if not (np.isfinite(crop_min) and np.isfinite(crop_max)):
            raise ValueError("crop heights must be finite")
        if crop_min >= crop_max:
            raise ValueError("crop.min_height must be < crop.max_height")

        restore_on_return = bool(value("velocity.restore_on_merge_return"))
        size_noise_max = float(value("velocity.size_change_noise_max_m"))
        if not np.isfinite(size_noise_max) or size_noise_max <= 0:
            raise ValueError("velocity.size_change_noise_max_m must be > 0")
        if not bool(value("velocity.size_change_noise")):
            size_noise_max = 0.0

        return {
            "cluster": ClusterParams(
                tolerance=float(value("cluster.tolerance")),
                min_points=int(value("cluster.min_points")),
                max_points=int(value("cluster.max_points")),
            ),
            "estimate": EstimatorParams(
                center_method=str(value("estimate.center_method")),
                max_footprint=float(value("estimate.max_footprint")),
                max_height=float(value("estimate.max_height")),
            ),
            "crop": (crop_min, crop_max),
            "fragment_merge": (FragmentMergeParams(
                min_elevation_m=float(
                    value("cluster.fragment_min_elevation_m")),
                ground_z=self.ground_z,
            ) if bool(value("cluster.merge_elevated_fragments")) else None),
            "vertical_rejoin": (
                VerticalRejoinParams(ground_z=self.ground_z)
                if bool(value("cluster.rejoin_vertical_fragments"))
                else None),
            "person_split": (
                PersonSplitParams(ground_z=self.ground_z)
                if bool(value("cluster.split_merged_people")) else None),
            "show_labels": bool(value("marker.show_labels")),
            "tracking": bool(value("tracker.enabled")),
            "tracker": TrackerParams(**{
                name: (int if name == "min_hits" else float)(
                    value(f"tracker.{name}")
                )
                for name in TRACKER_PARAMS
            }, merge_return_restore_velocity=restore_on_return,
                size_change_noise_max_m=size_noise_max),
            "motion_enabled": bool(value("motion.enabled")),
            "motion": validity_preset(
                str(value("motion.validity_preset")),
                MotionParams(**{
                    name: (bool if name in MOTION_BOOL_PARAMS else
                           int if name in MOTION_INT_PARAMS else float)(
                        value(f"motion.{name}")
                    )
                    for name in MOTION_PARAMS
                }, size_change_noise_max_m=size_noise_max,
                    reset_size_on_merge_return=restore_on_return),
            ),
            "validity_preset": str(value("motion.validity_preset")),
            "ttc": TtcParams(**{
                name: float(value(f"ttc.{name}")) for name in TTC_PARAMS
            }),
            "boundary": PlaneBoundary(
                (float(value("crane.face_point_x")),
                 float(value("crane.face_point_y"))),
                (float(value("crane.face_normal_x")),
                 float(value("crane.face_normal_y"))),
            ),
            "crane": CraneState((float(value("crane.velocity_x")),
                                 float(value("crane.velocity_y")))),
            "zones": (zones_from_flat(value("crane.exclusion_boxes"))
                      if bool(value("crane.exclusion_enabled")) else []),
            "show_motion": bool(value("marker.show_motion")),
            "arrow_s": _non_negative(float(value("marker.velocity_arrow_s")),
                                     "marker.velocity_arrow_s"),
            **self._read_crane_motion(value),
        }

    @staticmethod
    def _read_crane_motion(value):
        source = str(value("crane.motion_source"))
        if source not in CRANE_MOTION_SOURCES:
            raise ValueError(
                f"crane.motion_source must be one of {CRANE_MOTION_SOURCES}")
        lookup = str(value("tf.lookup_time"))
        if lookup not in TF_LOOKUP_TIMES:
            raise ValueError(
                f"tf.lookup_time must be one of {TF_LOOKUP_TIMES}")
        reference = [float(v) for v in value("crane.reference_pose")]
        if len(reference) != 3:
            raise ValueError("crane.reference_pose needs [x, y, yaw_deg]")
        if source == "tf" and (float(value("crane.velocity_x")) or
                               float(value("crane.velocity_y"))):
            raise ValueError("crane.velocity_x/y are for motion_source "
                             "static; tf measures the velocity")
        return {
            "crane_source": source,
            "crane_frame": str(value("crane.frame_id")),
            "crane_reference": Pose2D(reference[0], reference[1],
                                      math.radians(reference[2])),
            "crane_motion": CraneMotionParams(**{
                name: float(value(f"crane.velocity_{name}"))
                for name in CRANE_MOTION_PARAMS
            }),
            "tf_lookup": lookup,
            "tf_max_latest_age_s": _non_negative(
                float(value("tf.max_latest_age_s")), "tf.max_latest_age_s"),
        }

    def _apply_settings(self, settings):
        self.extractor = EuclideanClusterExtractor(settings["cluster"])
        self.estimator_params = settings["estimate"]
        self.crop = settings["crop"]
        self.fragment_merge = settings["fragment_merge"]
        self.vertical_rejoin = settings["vertical_rejoin"]
        self.person_split = settings["person_split"]
        self.show_labels = settings["show_labels"]
        if not settings["tracking"]:
            self.tracker = None
        elif self.tracker is None:
            self.tracker = ObjectTracker(settings["tracker"])
        else:
            # Keeps the current tracks; new values apply from the next frame.
            self.tracker.params = settings["tracker"]
        # Motion needs tracks; a new tracker also starts a new estimator.
        if self.tracker is None or not settings["motion_enabled"]:
            self.motion = None
        elif self.motion is None or self.motion_tracker is not self.tracker:
            self.motion = MotionEstimator(settings["motion"])
        else:
            self.motion.params = settings["motion"]
        self.motion_tracker = self.tracker
        self.ttc_params = settings["ttc"]
        self.validity_preset = settings["validity_preset"]
        self.boundary = settings["boundary"]
        self.crane = settings["crane"]
        self.zones = settings["zones"]
        self.show_motion = settings["show_motion"]
        self.arrow_s = settings["arrow_s"]
        self.tf_lookup = settings["tf_lookup"]
        self.tf_max_latest_age_s = settings["tf_max_latest_age_s"]
        self.crane_source = settings["crane_source"]
        self.crane_frame = settings["crane_frame"]
        self.mount = None
        if self.crane_source == "tf":
            self.mount = CraneMount(self.boundary,
                                    settings["crane_reference"],
                                    tuple(self.zones))
            estimator = getattr(self, "crane_estimator", None)
            if estimator is None:
                self.crane_estimator = CraneMotionEstimator(
                    settings["crane_motion"])
            else:
                estimator.params = settings["crane_motion"]

    def _settings_text(self):
        cluster = self.extractor.params
        estimate = self.estimator_params
        return (
            f"tolerance={cluster.tolerance}m "
            f"fragment_merge="
            f"{'off' if self.fragment_merge is None else self.fragment_merge.min_elevation_m} "
            f"vertical_rejoin={'off' if self.vertical_rejoin is None else 'on'} "
            f"person_split={'off' if self.person_split is None else 'on'} "
            f"points=[{cluster.min_points}, {cluster.max_points}] "
            f"crop={self.crop}m center={estimate.center_method} "
            f"max_footprint={estimate.max_footprint}m "
            f"max_height={estimate.max_height}m "
            f"tracking={self._tracker_text()} "
            f"motion={self._motion_text()}"
        )

    def _motion_text(self):
        if self.motion is None:
            return "off"
        face = self.boundary.describe()
        return (
            f"on(face={face['point_xy']} normal={face['normal_xy']} "
            f"validity={self.validity_preset} "
            f"margin={self.ttc_params.safety_margin_m}m "
            f"max_ttc={self.ttc_params.max_ttc_s}s "
            f"exclusion_zones={len(self.zones)} "
            f"crane={self._crane_text()} tf_lookup={self.tf_lookup})"
        )

    def _crane_text(self):
        if self.mount is None:
            return "static" if self.crane.static else "moving(parameter)"
        ref = self.mount.reference
        return (f"tf(frame={self.crane_frame or '<cloud frame>'} "
                f"reference=[{ref.x}, {ref.y}, "
                f"{math.degrees(ref.yaw):.1f}deg])")

    def _tracker_text(self):
        if self.tracker is None:
            return "off"
        params = self.tracker.params
        return (
            f"on(min_hits={params.min_hits} "
            f"max_coast={params.max_coast_s}s "
            f"merge_coast={params.merge_coast_s}s "
            f"restore_on_merge_return={params.merge_return_restore_velocity} "
            f"size_change_noise="
            f"{params.size_change_noise_max_m or 'off'} "
            f"gate={params.max_gate_distance}m)"
        )

    def _on_set_parameters(self, params):
        overrides = {}
        for param in params:
            if param.name in STARTUP_ONLY:
                return SetParametersResult(
                    successful=False,
                    reason=f"{param.name} can only be set at startup",
                )
            overrides[param.name] = param.value
        try:
            settings = self._read_settings(overrides)
        except (TypeError, ValueError) as exc:
            return SetParametersResult(successful=False, reason=str(exc))
        self._apply_settings(settings)
        self.get_logger().info(f"Settings changed: {self._settings_text()}")
        return SetParametersResult(successful=True)

    def lookup_transform(self, frame_id, stamp):
        """world <- frame_id TF at the scan stamp (tf.lookup_time "stamp").

        A static TF answers any stamp. A moving TF (/tf) that has not yet
        reached the stamp falls back to the latest one if it is at most
        tf.max_latest_age_s away from the stamp; otherwise None (no pose:
        the frame is reported without world frame, never with a stale one).
        """
        if self.tf_lookup == "latest":
            return self.tf_buffer.lookup_transform(
                self.world_frame, frame_id, Time())
        try:
            return self.tf_buffer.lookup_transform(
                self.world_frame, frame_id,
                Time.from_msg(stamp))
        except tf2_ros.ExtrapolationException:
            latest = self.tf_buffer.lookup_transform(
                self.world_frame, frame_id, Time())
            age = abs(stamp_to_ns(stamp)
                      - stamp_to_ns(latest.header.stamp)) * 1e-9
            if age > self.tf_max_latest_age_s:
                self.tf_counts["too_old"] += 1
                raise
            self.tf_counts["latest_fallback"] += 1
            return latest

    def lookup_pose(self, frame_id, stamp=None):
        """ReferencePose from TF, or None if unavailable or invalid."""
        try:
            stamped = self.lookup_transform(
                frame_id, stamp if stamp is not None else Time().to_msg())
            tf = stamped.transform
            return ReferencePose(
                (tf.rotation.x, tf.rotation.y,
                 tf.rotation.z, tf.rotation.w),
                (tf.translation.x, tf.translation.y,
                 tf.translation.z),
            )
        except (tf2_ros.TransformException, ValueError) as exc:
            self.get_logger().warn(
                f"No valid TF {self.world_frame} -> {frame_id} ({exc}); "
                f"boxes use the cloud frame, no height band",
                throttle_duration_sec=5.0,
            )
            return None

    def crane_pose(self, msg, cloud_pose):
        """Horizontal crane pose at the scan stamp, or None."""
        frame = self.crane_frame or msg.header.frame_id
        if frame == msg.header.frame_id:
            pose = cloud_pose
        else:
            pose = self.lookup_pose(frame, msg.header.stamp)
        if pose is None:
            return None
        x, y, _ = pose.translation
        return Pose2D(float(x), float(y),
                      yaw_of_quaternion(pose.rotation_xyzw))

    def process(self, msg):
        """Returns (points, ObjectFrame, track_ids, motion) for one message.

        track_ids is None when tracking is disabled; motion is None when
        motion is disabled, else (object_extras, frame_extras,
        motion_markers).
        """
        points = cloud_to_xyz(msg)
        pose = self.lookup_pose(msg.header.frame_id, msg.header.stamp)
        gravity_aligned = pose is not None
        crane_pose = None
        if gravity_aligned and self.mount is not None:
            crane_pose = self.crane_pose(msg, pose)
        if not gravity_aligned:
            self.no_tf_frames += 1
            pose = IDENTITY_POSE

        start = time.perf_counter()
        if gravity_aligned:
            band = height_band_mask(
                points, pose,
                self.ground_z + self.crop[0], self.ground_z + self.crop[1],
            )
            points = points[band]
        groups = self.extractor.extract(points)
        if self.fragment_merge is not None and gravity_aligned:
            groups, merged = merge_elevated_fragments(
                groups, pose.to_reference(points), self.fragment_merge)
            self.fragment_merges += merged
        if gravity_aligned and (self.vertical_rejoin is not None
                                or self.person_split is not None):
            world = pose.to_reference(points)
            if self.vertical_rejoin is not None:
                groups, rejoined = rejoin_vertical_fragments(
                    groups, world, self.vertical_rejoin)
                self.vertical_rejoins += rejoined
            if self.person_split is not None:
                groups, split = split_merged_people(
                    groups, world, self.person_split)
                self.person_splits += split
        middle = time.perf_counter()
        objects, rejected = estimate_objects(
            points, groups, pose, self.estimator_params,
        )
        end = time.perf_counter()

        self.cluster_ms.append((middle - start) * 1e3)
        self.estimate_ms.append((end - middle) * 1e3)
        self.total_rejected += rejected

        frame = ObjectFrame(
            stamp_ns=stamp_to_ns(msg.header.stamp),
            frame_id=msg.header.frame_id,
            reference_frame=(
                self.world_frame if gravity_aligned else msg.header.frame_id
            ),
            gravity_aligned=gravity_aligned,
            box_orientation_xyzw=pose.box_orientation_xyzw,
            objects=objects,
        )

        track_ids = None
        if self.tracker is not None:
            start = time.perf_counter()
            track_ids = self.tracker.update(
                frame.stamp_ns,
                [obj.center_reference for obj in objects],
                frame.reference_frame,
                boxes=[(obj.bbox_min, obj.bbox_max) for obj in objects],
            )
            self.track_ms.append((time.perf_counter() - start) * 1e3)

        motion = None
        if self.motion is not None:
            start = time.perf_counter()
            motion = self.motion_outputs(frame, pose, crane_pose)
            self.motion_ms.append((time.perf_counter() - start) * 1e3)
        return points, frame, track_ids, motion

    def crane_at(self, stamp, crane_pose):
        """(boundary, zones, CraneState, crane_source info) for one frame.

        Static: the fixed parameters, source None (output as before).
        TF: boundary and zones moved to the crane pose at the scan stamp,
        velocity from the pose history; no pose -> crane unknown.
        """
        if self.mount is None:
            return self.boundary, self.zones, self.crane, None
        source = {"source": "tf",
                  "frame_id": self.crane_frame or "<cloud frame>",
                  "reference_pose": self.mount.describe()["reference_pose"]}
        if crane_pose is None:
            source["pose_xy_yaw"] = None
            return (self.boundary, self.zones, CraneState(known=False),
                    source)
        crane = self.crane_estimator.update(stamp, crane_pose)
        boundary, zones = self.mount.at(crane_pose)
        source["pose_xy_yaw"] = [round(crane_pose.x, 3),
                                 round(crane_pose.y, 3),
                                 round(math.degrees(crane_pose.yaw), 3)]
        return boundary, zones, crane, source

    def motion_outputs(self, frame, pose, crane_pose=None):
        """Velocity validity, boundary distance and TTC of a tracked frame.

        Returns (object_extras, frame_extras, motion_markers).
        """
        world = frame.gravity_aligned
        stamp = frame.stamp_ns
        boundary, zones, crane, crane_source = self.crane_at(
            stamp, crane_pose)
        if self.mount is not None and crane_pose is None:
            world = False   # moving crane without pose: no boundary at all
        motions = self.motion.update(self.tracker, stamp, frame.objects,
                                     frame.gravity_aligned)
        extras, markers = [], []
        for obj, motion in zip(frame.objects, motions):
            risk = assess_boundary(
                motion, obj.bbox_min, obj.bbox_max, obj.center_reference,
                boundary, self.ttc_params, crane, zones, world,
            )
            self._count(motion.state, risk.status)
            extras.append({"motion": motion_to_dict(motion),
                           "crane_boundary": risk_to_dict(risk)})
            markers.append(self._motion_marker(obj, motion, risk, pose))

        predicted = []
        for track, motion in self.motion.predicted(self.tracker, stamp,
                                                   world):
            center = track.position
            half = self.motion.last_size(track.id)
            half = np.zeros(2) if half is None else half / 2.0
            box_min = np.concatenate([center[:2] - half, center[2:]])
            box_max = np.concatenate([center[:2] + half, center[2:]])
            risk = assess_boundary(
                motion, box_min, box_max, center, boundary,
                self.ttc_params, crane, zones, world,
            )
            predicted.append({
                "track_id": track.id,
                "center_reference": np.round(center, 3).tolist(),
                "since_update_s": round(motion.since_update_s, 3),
                "motion": motion_to_dict(motion),
                "crane_boundary": risk_to_dict(risk),
            })
        frame_extras = model_info(boundary, self.motion.params,
                                  self.ttc_params, crane, zones,
                                  frame.reference_frame, crane_source)
        frame_extras["predicted_tracks"] = predicted
        return extras, frame_extras, markers

    def _count(self, state, status):
        self.motion_states[state] = self.motion_states.get(state, 0) + 1
        self.ttc_status[status] = self.ttc_status.get(status, 0) + 1

    def _motion_marker(self, obj, motion, risk, pose):
        """Arrow and text for moving objects (and any valid TTC)."""
        if not self.show_motion or motion.state != "moving":
            return None
        velocity = np.array([motion.velocity[0], motion.velocity[1], 0.0])
        tip = obj.center_reference + velocity * self.arrow_s
        text = f"{motion.speed:.1f}m/s"
        if risk.status == "valid":
            text += f" TTC {risk.ttc:.1f}s"
        return {
            "arrow_end": (pose.to_cloud(tip[None])[0]
                          if self.arrow_s > 0 else None),
            "text": text,
            "alert": risk.status == "valid",
        }

    def callback(self, msg):
        start = time.perf_counter()
        self.received += 1

        try:
            points, frame, track_ids, motion = self.process(msg)
        except Exception as exc:
            # Keep the frame visible downstream as an empty result.
            self.failed += 1
            self.get_logger().error(f"Object estimation failed: {exc}")
            points = np.empty((0, 3), dtype=np.float32)
            frame = ObjectFrame(
                stamp_ns=stamp_to_ns(msg.header.stamp),
                frame_id=msg.header.frame_id,
                reference_frame=msg.header.frame_id,
                gravity_aligned=False,
                box_orientation_xyzw=IDENTITY_POSE.box_orientation_xyzw,
                objects=[],
            )
            # The tracker did not see this frame; the next real stamp
            # difference covers the gap.
            track_ids = None if self.tracker is None else []
            motion = None
            if self.motion is not None:
                info = model_info(self.boundary, self.motion.params,
                                  self.ttc_params, self.crane, self.zones,
                                  frame.reference_frame)
                info["predicted_tracks"] = []
                motion = ([], info, [])

        object_extras, frame_extras, motion_markers = motion or (
            None, None, None)
        self.object_publisher.publish(String(
            data=frame_to_json(frame, track_ids, object_extras, frame_extras)
        ))
        self.marker_publisher.publish(frame_to_markers(
            msg.header, frame.objects, show_labels=self.show_labels,
            track_ids=track_ids, motion_markers=motion_markers,
        ))
        self.points_publisher.publish(
            labeled_cloud(msg.header, points, frame.objects)
        )

        self.published += 1
        self.total_objects += len(frame.objects)
        elapsed_ms = (time.perf_counter() - start) * 1e3
        self.total_ms.append(elapsed_ms)

        if self.published % 30 == 0:
            tracks = track_ids or [None] * len(frame.objects)
            nearest = ", ".join(
                f"#{obj.id}"
                + (f"/T{track}" if track is not None else "")
                + f" {obj.distance:.1f}m "
                f"{np.round(obj.size, 1).tolist()} n={obj.point_count}"
                for obj, track in zip(frame.objects[:3], tracks)
            )
            self.get_logger().info(
                f"frames={self.published} objects={len(frame.objects)} "
                f"nearest=[{nearest}] processing={elapsed_ms:.1f}ms"
            )

    @staticmethod
    def _timing(values):
        if not values:
            return "n/a"
        p50, p95 = np.percentile(values, [50, 95])
        return f"p50={p50:.1f} p95={p95:.1f} max={max(values):.1f}ms"

    def report(self):
        mean = self.total_objects / self.published if self.published else 0.0
        self.get_logger().info(
            f"Object stats: "
            f"received={self.received}, "
            f"published={self.published}, "
            f"failed={self.failed}, "
            f"no_tf_frames={self.no_tf_frames}, "
            f"objects_per_frame={mean:.1f}, "
            f"rejected={self.total_rejected}, "
            f"fragment_merges={self.fragment_merges}, "
            f"vertical_rejoins={self.vertical_rejoins}, "
            f"person_splits={self.person_splits}, "
            f"track_merge_events="
            f"{getattr(self.tracker, 'merge_events', 0)}, "
            f"cluster {self._timing(self.cluster_ms)}, "
            f"estimate {self._timing(self.estimate_ms)}, "
            f"track {self._timing(self.track_ms)}, "
            f"motion {self._timing(self.motion_ms)}, "
            f"total {self._timing(self.total_ms)}"
        )
        if self.motion is not None:
            self.get_logger().info(
                f"Motion stats: states={self.motion_states}, "
                f"ttc_status={self.ttc_status}"
            )
        crane = ""
        if self.mount is not None:
            crane = (f", crane_velocity resets="
                     f"{self.crane_estimator.resets} outliers="
                     f"{self.crane_estimator.outliers}")
        self.get_logger().info(
            f"TF stats: lookup={self.tf_lookup}, "
            f"latest_fallback={self.tf_counts['latest_fallback']}, "
            f"too_old={self.tf_counts['too_old']}{crane}"
        )
        if self.tracker is not None:
            self.get_logger().info(
                f"Tracker stats: tracks_created={self.tracker.next_id}, "
                f"active={len(self.tracker.tracks)}, "
                f"confirmed={len(self.tracker.confirmed_tracks)}, "
                f"resets={self.tracker.resets}"
            )


def main():
    rclpy.init()
    node = None

    try:
        node = LidarObjectNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # A signal can invalidate the context while spin creates its wait
        # set. That is a normal shutdown; anything else is a real error.
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            node.report()
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
