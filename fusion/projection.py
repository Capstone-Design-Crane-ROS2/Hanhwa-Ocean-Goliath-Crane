"""Pinhole projection into the dataset's camera_A image (no ROS).

Moved from camera_work/scripts/gt_projection.py (Camera, validated against
the floor distance marks and the 15 m worker, centre pixel (972, 294)), with
N-point projection and TF construction added. NumPy only, so it runs in both
the camera venv and the system Python.

Transform chain
    cloud (OS1_A) --lidar pose--> world --inverse camera pose--> camera_A
                  --(x, -y, -z)--> optical --K--> pixel

camera_A is not a ROS optical frame: x right, y up, looking along -z.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lidar"))

from object_estimator import ReferencePose  # noqa: E402


NEAR = 0.1                              # near plane [m]
OPTICAL = np.array([1.0, -1.0, -1.0])   # camera_A -> optical
# Box corners: bottom 4 (0-3), then top 4 (4-7), same order as the GT and
# object_estimator.box_corners.
EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


class Camera:
    """camera_A intrinsics and pose.

    Args:
        K: (3, 3) intrinsic matrix (from /camera_info, no distortion).
        width, height: Image size in pixels.
        pose: ReferencePose world <- camera_A (the /tf_static transform).
    """

    def __init__(self, K, width, height, pose):
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.w, self.h = int(width), int(height)
        self.pose = pose

    @classmethod
    def from_tf(cls, K, width, height, rotation_xyzw, translation):
        """Build from the world -> camera_A transform (quaternion x, y, z, w)."""
        return cls(K, width, height, ReferencePose(rotation_xyzw, translation))

    def to_optical(self, world):
        """World points (N, 3) -> optical frame (N, 3); z is the depth."""
        pts = np.atleast_2d(np.asarray(world, dtype=np.float64))
        return self.pose.to_cloud(pts) * OPTICAL

    def _pixels(self, optical):
        return np.stack([
            self.K[0, 0] * optical[:, 0] / optical[:, 2] + self.K[0, 2],
            self.K[1, 1] * optical[:, 1] / optical[:, 2] + self.K[1, 2],
        ], axis=1)

    def project(self, world):
        """World points -> (pixels (N, 2), in_front (N,)).

        Pixels of points at or behind the near plane are NaN.
        """
        optical = self.to_optical(world)
        in_front = optical[:, 2] > NEAR
        uv = np.full((len(optical), 2), np.nan)
        if in_front.any():
            uv[in_front] = self._pixels(optical[in_front])
        return uv, in_front

    def project_points(self, world):
        """Like project, also returning depth and an in-image mask.

        Returns:
            (uv, depth, in_image): uv (N, 2) with NaN behind the near plane,
            depth (N,) optical z, in_image (N,) in front and inside
            [0, w) x [0, h).
        """
        optical = self.to_optical(world)
        depth = optical[:, 2]
        in_front = depth > NEAR
        uv = np.full((len(optical), 2), np.nan)
        if in_front.any():
            uv[in_front] = self._pixels(optical[in_front])
        with np.errstate(invalid="ignore"):
            in_image = (
                in_front
                & (uv[:, 0] >= 0) & (uv[:, 0] < self.w)
                & (uv[:, 1] >= 0) & (uv[:, 1] < self.h)
            )
        return uv, depth, in_image

    def box2d(self, corners_world):
        """8 world corners -> 2D box, or None if not visible.

        Edges crossing the near plane are clipped there, so boxes partly
        behind the camera still get a correct extent.

        Returns:
            dict(box=(u0, v0, u1, v1) clipped to the image,
                 full=(u0, v0, u1, v1) before clipping,
                 truncation=share of the full area outside the image, 0-1)
        """
        optical = self.to_optical(corners_world)
        front = optical[:, 2] > NEAR
        pts = list(optical[front])
        for a, b in EDGES:
            if front[a] != front[b]:
                s = (NEAR - optical[a, 2]) / (optical[b, 2] - optical[a, 2])
                pts.append(optical[a] + s * (optical[b] - optical[a]))
        if not pts:
            return None
        uv = self._pixels(np.array(pts))
        u0, v0 = uv.min(axis=0)
        u1, v1 = uv.max(axis=0)
        full = (u1 - u0) * (v1 - v0)
        cu0, cv0 = max(u0, 0.0), max(v0, 0.0)
        cu1, cv1 = min(u1, self.w - 1.0), min(v1, self.h - 1.0)
        if full <= 0 or cu1 <= cu0 or cv1 <= cv0:
            return None
        area = (cu1 - cu0) * (cv1 - cv0)
        return dict(box=(cu0, cv0, cu1, cv1), full=(u0, v0, u1, v1),
                    truncation=1.0 - area / full)


def cloud_to_world(points, lidar_pose):
    """OS1_A points (N, 3) -> world, with the world <- OS1_A ReferencePose."""
    return lidar_pose.to_reference(points)
