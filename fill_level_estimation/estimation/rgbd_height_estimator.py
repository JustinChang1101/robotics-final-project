from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import cv2

from estimation.height_estimator import HeightEstimate


@dataclass
class RGBDRefinement:
    """3-D replacement for a 2-D fill-height estimate."""

    valid: bool
    ratio: Optional[float]
    reason: str
    top_depth_m: Optional[float] = None
    surface_depth_m: Optional[float] = None
    bottom_depth_m: Optional[float] = None


class RGBDHeightEstimator:
    """Measure fill height along the cup's 3-D axis.

    The RGB segmentation locates the cup top, liquid surface, and cup bottom.
    Registered depth plus CameraInfo then turn those image locations into 3-D
    points.  Projecting the surface point onto the cup's own top-to-bottom axis
    removes the perspective error caused by a pitched chest camera.
    """

    def __init__(
        self,
        central_band_ratio: float = 0.40,
        sample_half_height_px: int = 3,
        min_depth_samples: int = 12,
        min_depth_m: float = 0.10,
        max_depth_m: float = 3.00,
    ):
        self.central_band_ratio = central_band_ratio
        self.sample_half_height_px = sample_half_height_px
        self.min_depth_samples = min_depth_samples
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m

    def refine(
        self,
        cup_mask: np.ndarray,
        depth_m: np.ndarray,
        camera_matrix: np.ndarray,
        estimate: HeightEstimate,
        distortion: Optional[np.ndarray] = None,
    ) -> RGBDRefinement:
        """Return the fill ratio from aligned depth, or an invalid refinement."""
        if not estimate.valid or estimate.surface_y is None:
            return RGBDRefinement(False, None, "invalid_2d_estimate")
        if cup_mask.shape != depth_m.shape:
            return RGBDRefinement(False, None, "depth_not_aligned_to_color")
        if camera_matrix.shape != (3, 3):
            return RGBDRefinement(False, None, "invalid_camera_matrix")

        fx, fy = float(camera_matrix[0, 0]), float(camera_matrix[1, 1])
        cx, cy = float(camera_matrix[0, 2]), float(camera_matrix[1, 2])
        if fx <= 0.0 or fy <= 0.0:
            return RGBDRefinement(False, None, "invalid_camera_intrinsics")

        left, right = estimate.cup_left, estimate.cup_right
        top, bottom = estimate.cup_top, estimate.cup_bottom
        if None in (left, right, top, bottom):
            return RGBDRefinement(False, None, "missing_cup_geometry")

        width = right - left + 1
        band_width = max(1, int(width * self.central_band_ratio))
        center_x = (left + right) // 2
        x0 = max(0, center_x - band_width // 2)
        x1 = min(depth_m.shape[1] - 1, x0 + band_width - 1)

        top_point, top_depth = self._sample_point(
            cup_mask, depth_m, top, x0, x1, fx, fy, cx, cy, distortion
        )
        surface_point, surface_depth = self._sample_point(
            cup_mask, depth_m, estimate.surface_y, x0, x1, fx, fy, cx, cy, distortion
        )
        bottom_point, bottom_depth = self._sample_point(
            cup_mask, depth_m, bottom, x0, x1, fx, fy, cx, cy, distortion
        )

        if top_point is None or surface_point is None or bottom_point is None:
            return RGBDRefinement(
                False, None, "insufficient_valid_depth",
                top_depth, surface_depth, bottom_depth,
            )

        # The cup's physical vertical direction is inferred from the detected
        # top and bottom, so the camera may be pitched or looking down at it.
        bottom_to_top = top_point - bottom_point
        axis_squared = float(np.dot(bottom_to_top, bottom_to_top))
        if axis_squared < 1e-8:
            return RGBDRefinement(
                False, None, "cup_3d_axis_too_short",
                top_depth, surface_depth, bottom_depth,
            )

        ratio = float(np.dot(surface_point - bottom_point, bottom_to_top) / axis_squared)
        if ratio < -0.10 or ratio > 1.10:
            return RGBDRefinement(
                False, None, "surface_outside_3d_cup_axis",
                top_depth, surface_depth, bottom_depth,
            )

        return RGBDRefinement(
            True, float(np.clip(ratio, 0.0, 1.0)), "ok",
            top_depth, surface_depth, bottom_depth,
        )

    def _sample_point(
        self,
        cup_mask: np.ndarray,
        depth_m: np.ndarray,
        y: int,
        x0: int,
        x1: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        distortion: Optional[np.ndarray],
    ) -> tuple[Optional[np.ndarray], Optional[float]]:
        """Robustly deproject depth near one horizontal cup line."""
        y0 = max(0, y - self.sample_half_height_px)
        y1 = min(depth_m.shape[0] - 1, y + self.sample_half_height_px)
        depth_patch = depth_m[y0:y1 + 1, x0:x1 + 1]
        cup_patch = cup_mask[y0:y1 + 1, x0:x1 + 1].astype(bool)

        rows, cols = np.indices(depth_patch.shape)
        valid = (
            cup_patch
            & np.isfinite(depth_patch)
            & (depth_patch >= self.min_depth_m)
            & (depth_patch <= self.max_depth_m)
        )
        if int(valid.sum()) < self.min_depth_samples:
            return None, None

        z = depth_patch[valid].astype(np.float64)
        u = (cols[valid] + x0).astype(np.float64)
        v = (rows[valid] + y0).astype(np.float64)
        pixels = np.column_stack((u, v)).reshape(-1, 1, 2)
        normalized = cv2.undistortPoints(
            pixels, np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
            distortion,
        ).reshape(-1, 2)
        points = np.column_stack((normalized[:, 0] * z, normalized[:, 1] * z, z))
        point = np.median(points, axis=0)
        return point, float(np.median(z))
