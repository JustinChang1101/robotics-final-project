from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


class TemporalFilter:
    """Combine a short median window with an exponential moving average."""

    def __init__(self, alpha: float = 0.35, window_size: int = 5,
                 max_frame_jump: float = 0.18):
        self.alpha = alpha
        self.values = deque(maxlen=window_size)
        self.max_frame_jump = max_frame_jump
        self.filtered: Optional[float] = None

    def reset(self):
        self.values.clear()
        self.filtered = None

    def update(self, value: float) -> Optional[float]:
        """Update the filtered value; return None for a rejected outlier."""
        value = float(np.clip(value, 0.0, 1.0))

        if self.filtered is not None and abs(value - self.filtered) > self.max_frame_jump:
            # Keep a possible real rapid change if several consecutive frames agree.
            if len(self.values) < 2:
                self.values.append(value)
                return None
            recent_median = float(np.median(list(self.values)))
            if abs(value - recent_median) > self.max_frame_jump:
                self.values.append(value)
                return None

        self.values.append(value)
        median_value = float(np.median(list(self.values)))

        if self.filtered is None:
            self.filtered = median_value
        else:
            self.filtered = self.alpha * median_value + (1.0 - self.alpha) * self.filtered

        return self.filtered
