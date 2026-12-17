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
        """Estimate fill height from the top edge of the filled-region mask."""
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

        # Match the ratio to the visible green overlay: its topmost row is the
        # liquid surface.  The cup mask still supplies the top and bottom used
        # to convert that pixel position into a height ratio.
        filled_rows = np.flatnonzero(filled.any(axis=1))
        if len(filled_rows) == 0:
            return HeightEstimate(
                True, 0.0, "no_filled_region",
                top, bottom, bottom, left, right
            )

        surface_y = int(filled_rows[0])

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
