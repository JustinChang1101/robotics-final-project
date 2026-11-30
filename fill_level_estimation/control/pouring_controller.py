from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class PouringDecision:
    status: str
    stop_pouring: bool
    stop_threshold: float
    predicted_ratio: Optional[float]
    reason: str


class PouringController:
    """Generate a stop recommendation from filtered fill-level measurements."""

    def __init__(self, target_ratio: float = 0.8, lead_ratio: float = 0.04,
                 confirm_frames: int = 3, latch_stop: bool = True):
        self.target_ratio = target_ratio
        self.lead_ratio = lead_ratio
        self.confirm_frames = confirm_frames
        self.latch_stop = latch_stop
        self._above_count = 0
        self._stopped = False
        self._previous_ratio = None
        self._previous_time = None

    def reset(self):
        self._above_count = 0
        self._stopped = False
        self._previous_ratio = None
        self._previous_time = None

    def update(self, ratio: float, timestamp: float,
               stop_latency: float = 0.0) -> PouringDecision:
        """Estimate fill-rate and decide whether a stop command should be sent."""
        if self._stopped and self.latch_stop:
            return PouringDecision("stop", True, self.target_ratio - self.lead_ratio,
                                   None, "stop_already_latched")

        rate = 0.0
        if self._previous_ratio is not None and self._previous_time is not None:
            dt = max(1e-3, timestamp - self._previous_time)
            rate = max(0.0, (ratio - self._previous_ratio) / dt)

        predicted = min(1.0, ratio + rate * max(0.0, stop_latency))
        threshold = max(0.0, self.target_ratio - self.lead_ratio)

        if predicted >= threshold:
            self._above_count += 1
        else:
            self._above_count = 0

        self._previous_ratio = ratio
        self._previous_time = timestamp

        if self._above_count >= self.confirm_frames:
            self._stopped = True
            return PouringDecision("stop", True, threshold, predicted,
                                   "target_threshold_confirmed")

        return PouringDecision("pouring", False, threshold, predicted,
                               "below_stop_threshold")
