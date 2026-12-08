from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class HeightEstimate:
    valid: bool
    raw_ratio: Optional[float]
    reason: str
    cup_top: Optional[int] = None
    cup_bottom: Optional[int] = None
    surface_y: Optional[int] = None
    cup_left: Optional[int] = None
    cup_right: Optional[int] = None


def _bottommost_true_interval(values: np.ndarray) -> tuple[int, int] | None:
    """Return the contiguous True interval closest to the cup bottom."""
    indices = np.flatnonzero(values)
    if len(indices) == 0:
        return None
    splits = np.where(np.diff(indices) > 1)[0] + 1
    groups = np.split(indices, splits)
    group = max(groups, key=lambda item: item[-1])
    return int(group[0]), int(group[-1])


class HeightEstimator:
    """Estimate fill height from cup and filled-region segmentation masks."""

    def __init__(
        self,
        side_margin_ratio: float = 0.15,
        row_occupancy_threshold: float = 0.35,
        central_band_ratio: float = 0.60,
        min_confidence: float = 0.25,
    ):
        self.side_margin_ratio = side_margin_ratio
        self.row_occupancy_threshold = row_occupancy_threshold
        self.central_band_ratio = central_band_ratio
        self.min_confidence = min_confidence

    def estimate(self, cup_mask: np.ndarray, filled_mask: np.ndarray,
                 cup_confidence: float = 1.0,
                 filled_confidence: float = 1.0) -> HeightEstimate:
        """Estimate the median surface height inside the detected cup mask."""
        if cup_mask is None or filled_mask is None:
            return HeightEstimate(False, None, "missing_mask")
        if min(cup_confidence, filled_confidence) < self.min_confidence:
            return HeightEstimate(False, None, "low_detection_confidence")

        cup = cup_mask.astype(bool)
        filled = filled_mask.astype(bool)
        if cup.shape != filled.shape:
            return HeightEstimate(False, None, "mask_shape_mismatch")

        ys, xs = np.where(cup)
        if len(xs) < 100:
            return HeightEstimate(False, None, "cup_mask_too_small")

        left, right = int(xs.min()), int(xs.max())
        top, bottom = int(ys.min()), int(ys.max())
        width = right - left + 1
        height = bottom - top + 1
        if width < 10 or height < 10:
            return HeightEstimate(False, None, "invalid_cup_geometry")

        # Restrict analysis to the inner part of the cup to avoid side-wall reflections.
        side_margin = int(width * self.side_margin_ratio)
        inner_left = left + side_margin
        inner_right = right - side_margin
        if inner_right <= inner_left:
            return HeightEstimate(False, None, "cup_inner_region_too_small")

        # Focus on the central band to reduce errors from sloped piles and side-wall reflections.
        central_width = max(1, int((inner_right - inner_left + 1) * self.central_band_ratio))
        center_x = (inner_left + inner_right) // 2
        inner_left = max(inner_left, center_x - central_width // 2)
        inner_right = min(inner_right, inner_left + central_width - 1)

        row_occupancy = np.zeros(height, dtype=np.float32)

        for y in range(top, bottom + 1):
            cup_row = cup[y, inner_left:inner_right + 1]
            fill_row = filled[y, inner_left:inner_right + 1]
            valid_columns = cup_row
            count = int(valid_columns.sum())
            if count == 0:
                continue
            row_occupancy[y - top] = float((fill_row & valid_columns).sum()) / count

        # Use the lowest detected filled segment.  Its lower boundary is treated as
        # the cup bottom below, rather than as a measurement from filled_mask.
        occupied = row_occupancy >= self.row_occupancy_threshold
        interval = _bottommost_true_interval(occupied)
        if interval is None:
            return HeightEstimate(
                True, 0.0, "no_filled_region",
                top, bottom, bottom, left, right
            )

        start, _ = interval
        surface_y = top + start

        # Reject detections too close to the cup rim or outside the usable height.
        if surface_y < top or surface_y > bottom:
            return HeightEstimate(False, None, "surface_out_of_range")

        # Always use cup_mask's bottom as the base height.  The filled-region mask
        # supplies only the surface height because its lower edge is often noisy.
        ratio = (bottom - surface_y) / max(1, (bottom - top))
        ratio = float(np.clip(ratio, 0.0, 1.0))

        return HeightEstimate(
            True, ratio, "ok",
            top, bottom, surface_y, left, right
        )
