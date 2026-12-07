from __future__ import annotations

from dataclasses import dataclass

from func.frame_data import FrameDataValue


@dataclass
class RopEstimate:
    instantaneous: float
    smoothed: float
    delta_seconds: float


class RopEstimator:
    def __init__(self, ema_alpha: float = 0.35):
        self.ema_alpha = ema_alpha
        self._last_frame: FrameDataValue | None = None
        self._smoothed_rop: float = 0.0

    def update(self, frame: FrameDataValue) -> RopEstimate:
        if self._last_frame is None:
            self._last_frame = frame
            return RopEstimate(instantaneous=0.0, smoothed=0.0, delta_seconds=0.0)

        previous_dt = self._last_frame.timestamp_datetime()
        current_dt = frame.timestamp_datetime()
        delta_seconds = max((current_dt - previous_dt).total_seconds(), 0.0)
        if delta_seconds <= 0:
            instantaneous = 0.0
        else:
            instantaneous = (frame.depth - self._last_frame.depth) / delta_seconds

        self._smoothed_rop = self.ema_alpha * instantaneous + (1 - self.ema_alpha) * self._smoothed_rop
        self._last_frame = frame
        return RopEstimate(
            instantaneous=instantaneous,
            smoothed=self._smoothed_rop,
            delta_seconds=delta_seconds,
        )
