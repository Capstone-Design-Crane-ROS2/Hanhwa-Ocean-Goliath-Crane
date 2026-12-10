"""Crane safety system launch without a ROS2 package (ExecuteProcess).

The repository has no package.xml / setup.py: every node is a script run by
an interpreter, as in the docs. This file starts the same commands and stops
them together (Ctrl-C, or after the bag with exit_on_bag_end:=true).

    LiDAR (system python3, lidar_nodes selects which):
        merge  lidar_merge_360    /point_cloud_A + /rgb -> /point_cloud_360
        roi    lidar_roi_node     -> /lidar/points_roi
        voxel  lidar_voxel_node   -> /lidar/points_voxel
        ground lidar_ground_node  -> /lidar/points_preprocessed (remapped
                                     here; code default /lidar/points_nonground)
        object lidar_object_node  -> /lidar/objects (+ markers, points)
    Risk (system python3): risk_node /lidar/objects -> /risk/state,
        /risk/level, /risk/markers; params config/risk.yaml (+ overrides)
    Camera (optional, separate venv interpreter): camera_detector_node
    Fusion (optional, system python3): fusion_node, given
        system_params_file:=<params_file> so its crane front, monitoring zone
        and crane mask come from the same lidar_object_node.crane values as
        the risk path (fusion/crane_site.py)
        Camera and fusion code: fusion_dir (on release/v1.0 the same
        checkout as repo_dir).
    Overlay (optional, system python3, enable_overlay): fusion_overlay_node
        /rgb + /fusion/objects + /risk/state -> /fusion/overlay (display
        only, not in measured runs; fusion_dir required)
    Optional: ros2 bag play (bag_path), RViz2, tools/risk_topic_monitor.py

Usage:
    source /opt/ros/humble/setup.bash
    ros2 launch launch/crane_safety.launch.py \
        params_file:=config/system/dataset_20261122.yaml \
        bag_path:=<bag directory>/bag exit_on_bag_end:=true
    # thresholds: risk_params:=<yaml> and/or
    #             risk_overrides:="t_warn_s:=2.5 raise_frames_caution:=3"
    # camera + fusion:
    #   enable_camera:=true enable_fusion:=true fusion_dir:=<checkout>
    #   camera_python:=$HOME/venv_camera/bin/python bag_delay_s:=15.0
    # real recording 2026-11-19 (topic remaps, world TF, no /clock):
    #   tools/run_real_bags.sh passes params_file:=config/system/
    #   real_20261119.yaml with bag_topics / bag_remaps / static_tf
    #   (values in that YAML's header). All three default to empty: the
    #   simulation runs are unchanged.

ROS_DOMAIN_ID: ros_domain_id (default: current ROS_DOMAIN_ID, else 11) is set
for every started process, including the bag player and RViz2.
"""

import os

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import EnvironmentVariable, LaunchConfiguration

REPO_DEFAULT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LIDAR_NODES = (
    ("merge", "lidar_merge_360", "lidar/lidar_merge_360.py", []),
    ("roi", "lidar_roi_node", "lidar/lidar_roi_node.py", []),
    ("voxel", "lidar_voxel_node", "lidar/lidar_voxel_node.py", []),
    ("ground", "lidar_ground_node", "lidar/lidar_ground_node.py",
     ["-p", "output_topic:=/lidar/points_preprocessed"]),
    ("object", "lidar_object_node", "lidar/lidar_object_node.py", []),
)

ARGS = [
    ("repo_dir", REPO_DEFAULT, "this repository (lidar/, risk/, tools/)"),
    ("python", "python3", "interpreter for LiDAR, risk and fusion nodes"),
    ("params_file", "", "dataset/site params YAML for the LiDAR nodes "
     "(config/system/dataset_*.yaml); empty = code defaults"),
    ("lidar_nodes", "merge,roi,voxel,ground,object",
     "comma list of LiDAR nodes to start (empty = none)"),
    ("enable_risk", "true", "start risk_node"),
    ("risk_params", os.path.join(REPO_DEFAULT, "config", "risk.yaml"),
     "risk_node params YAML (thresholds, times)"),
    ("risk_overrides", "", "space separated name:=value for risk.<name> "
     "parameters, e.g. 't_warn_s:=2.5 raise_frames_caution:=3'"),
    ("enable_camera", "false", "start the YOLO camera node (fusion_dir, "
     "camera_python required)"),
    ("enable_fusion", "false", "start fusion_node (fusion_dir required)"),
    ("enable_overlay", "false", "start fusion_overlay_node (/fusion/overlay "
     "with the risk band; display only; fusion_dir required)"),
    ("fusion_overrides", "", "space separated name:=value parameters for "
     "fusion_node, e.g. 'max_wait_s:=0.75' (the demo window); empty = node "
     "defaults"),
    ("overlay_overrides", "", "space separated name:=value parameters for "
     "fusion_overlay_node, e.g. 'stabilize:=true' (the demo window); empty "
     "= node defaults"),
    ("fusion_dir", "", "checkout that contains camera/ and fusion/"),
    ("camera_python", "", "interpreter of the camera venv, e.g. "
     "~/venv_camera/bin/python"),
    ("camera_model", "", "camera model directory (empty = node default)"),
    ("bag_path", "", "bag directory to play (empty = play it yourself)"),
    ("bag_rate", "1.0", "ros2 bag play --rate"),
    ("bag_play_args", "", "extra space separated ros2 bag play options, "
     "e.g. '--wait-for-all-acked 2000' (real data: the player exited before "
     "its last 1-2 scans were delivered); empty = none"),
    ("bag_topics", "", "space separated topics to play (ros2 bag play "
     "--topics); empty = all"),
    ("bag_remaps", "", "space separated from:=to topic remaps for the bag "
     "player (ros2 bag play --remap), e.g. real data "
     "'/livox/points:=/point_cloud_A'; empty = none"),
    ("static_tf", "", "extra static transforms, ';' separated, each "
     "'x y z qx qy qz qw parent child' (tf2_ros static_transform_publisher), "
     "e.g. the real data world -> camera_link; empty = none"),
    ("bag_delay_s", "4.0", "seconds to wait before playback"),
    ("bag_ready_file", "", "start playback as soon as this file exists "
     "(the demo window creates it when the nodes are ready); bag_delay_s "
     "is then the longest wait; empty = always wait bag_delay_s"),
    ("exit_on_bag_end", "false", "shut everything down after playback"),
    ("stagger_s", "0", "start the processes one after another instead of "
     "all at once (seconds scale: LiDAR nodes 0-1.2, risk 1.5, camera 2, "
     "fusion 3, overlay 3.5, RViz 5 times this); 0 = all at once"),
    ("rviz", "false", "start RViz2"),
    ("rviz_prefix", "", "command put before rviz2, e.g. a VirtualGL wrapper "
     "to draw on the GPU from a remote desktop; empty = none"),
    ("rviz_config", os.path.join(REPO_DEFAULT, "config", "rviz",
                                 "crane_safety_20261122.rviz"),
     "RViz2 config"),
    ("monitor_out", "", "write a tools/risk_topic_monitor.py report here"),
]


def _bool(get, name):
    value = get(name).strip().lower()
    if value not in ("true", "false", "1", "0"):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value in ("true", "1")


def _overrides(get, name):
    """["-p", "a:=1", ...] from a space separated 'a:=1 b:=2' argument."""
    out = []
    for item in get(name).split():
        if ":=" not in item:
            raise ValueError(f"{name} item {item!r} needs :=")
        out += ["-p", item]
    return out


def _file(path, what):
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


def _setup(context):
    def get(name):
        return LaunchConfiguration(name).perform(context)

    repo = os.path.abspath(os.path.expanduser(get("repo_dir")))
    python = get("python")
    params = get("params_file")
    params = _file(params, "params_file") if params else ""
    env = {"ROS_DOMAIN_ID": get("ros_domain_id"), "PYTHONUNBUFFERED": "1"}

    def process(name, cmd):
        return ExecuteProcess(cmd=cmd, name=name, output="screen",
                              additional_env=env, sigterm_timeout="10",
                              sigkill_timeout="10")

    def node(name, script, ros_args=(), interpreter=python, root=repo,
             params_files=()):
        path = _file(os.path.join(root, script), name)
        args = []
        for item in params_files:
            args += ["--params-file", item]
        args += list(ros_args)
        cmd = [interpreter, path] + (["--ros-args"] + args if args else [])
        return process(name, cmd)

    stagger = float(get("stagger_s"))

    def later(action, t):
        """action started t * stagger_s seconds after launch."""
        if stagger <= 0 or t <= 0:
            return action
        return TimerAction(period=t * stagger, actions=[action])

    actions = [LogInfo(msg=f"repo={repo} params={params or '(defaults)'} "
                           f"ROS_DOMAIN_ID={env['ROS_DOMAIN_ID']}")]
    for index, item in enumerate(
            t for t in get("static_tf").split(";") if t.strip()):
        fields = item.split()
        if len(fields) != 9:
            raise ValueError(f"static_tf item {item!r} needs "
                             f"'x y z qx qy qz qw parent child'")
        for value in fields[:7]:
            float(value)   # raises on a typo instead of a silent identity
        names = ("--x", "--y", "--z", "--qx", "--qy", "--qz", "--qw")
        # The executable itself, not "ros2 run": the ros2 run wrapper did
        # not stop on SIGINT (escalated to SIGTERM after 10 s).
        from ament_index_python.packages import get_package_prefix
        cmd = [os.path.join(get_package_prefix("tf2_ros"), "lib", "tf2_ros",
                            "static_transform_publisher")]
        for name, value in zip(names, fields[:7]):
            cmd += [name, value]
        cmd += ["--frame-id", fields[7], "--child-frame-id", fields[8]]
        actions.append(process(f"static_tf_{index}", cmd))
    wanted = [n.strip() for n in get("lidar_nodes").split(",") if n.strip()]
    known = {key for key, *_ in LIDAR_NODES}
    unknown = set(wanted) - known
    if unknown:
        raise ValueError(f"unknown lidar_nodes {sorted(unknown)}; "
                         f"choose from {sorted(known)}")
    started = 0
    for key, name, script, extra in LIDAR_NODES:
        if key in wanted:
            actions.append(later(node(name, script, extra,
                                      params_files=[params] if params else []),
                                 0.3 * started))
            started += 1

    if _bool(get, "enable_risk"):
        risk_files = [_file(get("risk_params"), "risk_params")]
        overrides = []
        for item in get("risk_overrides").split():
            if ":=" not in item:
                raise ValueError(f"risk_overrides item {item!r} needs :=")
            # short_labels is a node parameter, the rest are risk.<name>
            key = item.split(":=", 1)[0]
            overrides += ["-p", item if key == "short_labels"
                          else f"risk.{item}"]
        actions.append(later(node("risk_node", "risk/risk_node.py", overrides,
                                  params_files=risk_files), 1.5))

    fusion_dir = os.path.expanduser(get("fusion_dir"))
    if _bool(get, "enable_camera"):
        camera_python = os.path.expanduser(get("camera_python"))
        if not fusion_dir or not camera_python:
            raise ValueError("enable_camera needs fusion_dir and "
                             "camera_python")
        model = get("camera_model")
        extra = ["-p", f"model:={os.path.expanduser(model)}"] if model else []
        # params_file: the 2nd dataset config sets sync_topic (LiDAR-paired
        # images first); the others have no camera_detector_node section.
        actions.append(later(node(
            "camera_detector_node", "camera/camera_detector_node.py", extra,
            interpreter=_file(camera_python, "camera_python"),
            root=fusion_dir, params_files=[params] if params else []), 2.0))
    if _bool(get, "enable_fusion"):
        if not fusion_dir:
            raise ValueError("enable_fusion needs fusion_dir")
        extra = ["-p", f"system_params_file:={params}"] if params else []
        extra += _overrides(get, "fusion_overrides")
        actions.append(later(node("fusion_node", "fusion/fusion_node.py",
                                  extra, root=fusion_dir), 3.0))

    if _bool(get, "enable_overlay"):
        if not fusion_dir:
            raise ValueError("enable_overlay needs fusion_dir")
        actions.append(later(node("fusion_overlay_node",
                                  "fusion/fusion_overlay_node.py",
                                  _overrides(get, "overlay_overrides"),
                                  root=fusion_dir), 3.5))

    if _bool(get, "rviz"):
        actions.append(later(process("rviz2", get("rviz_prefix").split() + [
            "rviz2", "-d", _file(get("rviz_config"), "rviz_config")]), 5.0))

    monitor_out = get("monitor_out")
    if monitor_out:
        actions.append(process("risk_topic_monitor", [
            python, _file(os.path.join(repo, "tools/risk_topic_monitor.py"),
                          "monitor"),
            "--out", os.path.abspath(os.path.expanduser(monitor_out))]))

    bag = get("bag_path")
    if bag:
        bag = os.path.abspath(os.path.expanduser(bag))
        if not os.path.exists(bag):
            raise FileNotFoundError(f"bag_path not found: {bag}")
        cmd = ["ros2", "bag", "play", bag, "--rate", get("bag_rate")]
        cmd += get("bag_play_args").split()
        topics = get("bag_topics").split()
        if topics:
            cmd += ["--topics"] + topics
        remaps = get("bag_remaps").split()
        for item in remaps:
            if ":=" not in item:
                raise ValueError(f"bag_remaps item {item!r} needs :=")
        if remaps:
            cmd += ["--remap"] + remaps
        play = process("bag_play", cmd)
        ready = get("bag_ready_file")
        if ready:
            # poll every 0.2 s, at most bag_delay_s, then play
            ticks = max(1, int(float(get("bag_delay_s")) / 0.2))
            wait = process("bag_wait", [
                "sh", "-c", f'i=0; while [ ! -e "$0" ] && [ $i -lt {ticks} ];'
                ' do sleep 0.2; i=$((i+1)); done',
                os.path.abspath(os.path.expanduser(ready))])
            actions.append(wait)
            actions.append(RegisterEventHandler(OnProcessExit(
                target_action=wait, on_exit=[play])))
        else:
            actions.append(TimerAction(period=float(get("bag_delay_s")),
                                       actions=[play]))
        if _bool(get, "exit_on_bag_end"):
            actions.append(RegisterEventHandler(OnProcessExit(
                target_action=play,
                on_exit=[TimerAction(period=3.0, actions=[
                    EmitEvent(event=Shutdown(reason="bag finished"))])])))
    return actions


def generate_launch_description():
    declared = [DeclareLaunchArgument(name, default_value=default,
                                      description=text)
                for name, default, text in ARGS]
    declared.append(DeclareLaunchArgument(
        "ros_domain_id",
        default_value=EnvironmentVariable("ROS_DOMAIN_ID",
                                          default_value="11"),
        description="ROS_DOMAIN_ID for all started processes"))
    return LaunchDescription(declared + [OpaqueFunction(function=_setup)])
