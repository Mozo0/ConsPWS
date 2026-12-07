from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from func.frame_data import FrameDataValue

STATE_LABELS = [
    "Other.Static",
    "Other.SurfaceOperation",
    "Other.Complex",
    "Drlg.Rotary",
    "Drlg.Slide",
    "Drlg.BackReam",
    "Drlg.Ream",
    "Drlg.Circulate",
    "Drlg.Connection",
    "POH.PullOut",
    "TIH.RunIn",
    "TIH.Connection",
]

COARSE_COLOR_FAMILIES = {
    "Other": {
        "Other.Static": "#8a8f98",
        "Other.SurfaceOperation": "#5f6b7a",
        "Other.Complex": "#2f3a47",
    },
    "Drlg": {
        "Drlg.Rotary": "#1b9e77",
        "Drlg.Slide": "#3cbf97",
        "Drlg.BackReam": "#12805f",
        "Drlg.Ream": "#52c98e",
        "Drlg.Circulate": "#0f6a53",
        "Drlg.Connection": "#7ad3b0",
    },
    "POH": {
        "POH.PullOut": "#d95f02",
    },
    "TIH": {
        "TIH.RunIn": "#7570b3",
        "TIH.Connection": "#9d94d2",
    },
}


def coarse_label_of(state_label: str) -> str:
    return state_label.split(".", 1)[0]


@dataclass
class PreprocessedFrame:
    frame: FrameDataValue
    timestamp_epoch: float
    delta_seconds: float
    rop: float
    flow: float
    pump_output: float
    hook_height: float


@dataclass
class SequentialFrame:
    preprocessed: PreprocessedFrame
    features: dict[str, float | bool]
    window_size: int


@dataclass
class LabelerVote:
    labeler_name: str
    state_label: str
    score: float
    reason: str


@dataclass
class EncoderFrameResult:
    sequential_frame: SequentialFrame
    local_scores: dict[str, float]
    normalized_scores: dict[str, float]
    votes: list[LabelerVote] = field(default_factory=list)


@dataclass
class ConditionPrediction:
    timestamp_text: str
    state_label: str
    coarse_label: str
    confidence: float
    candidate_labels: list[str]
    rule_hits: list[str]
    raw_score: float
    frame_index: int
    metadata: dict[str, Any] = field(default_factory=dict)
