"""TT-RTC conditioning with shared fixed-overlap AutoHorizon playback."""

from manimux.runtime.fixed_overlap_autohorizon import FixedOverlapAutoHorizon
from manimux.runtime.train_time_rtc_ahs import TrainTimeRtcFixedOverlap


class TrainTimeRtcAutoHorizonStrategy(TrainTimeRtcFixedOverlap, FixedOverlapAutoHorizon):
    label = "TT-RTC + AutoHorizon fixed overlap"
