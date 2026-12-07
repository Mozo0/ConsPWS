from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from func import GlobalVar
from func.condition_plot import plot_depth_hookload_window
from func.condition_types import (
    ConditionPrediction,
    EncoderFrameResult,
    LabelerVote,
    PreprocessedFrame,
    SequentialFrame,
    STATE_LABELS,
    coarse_label_of,
)
from func.decoder import StateConstraintDecoder
from func.rop_estimator import RopEstimator


@dataclass
class ConditionConfig:
    decoder_window_size: int = 200
    post_interval: int = 0
    feature_window_size: int = 7
    ema_alpha: float = 0.35
    zero_thresholds: dict[str, float] | None = None
    positive_thresholds: dict[str, float] | None = None
    near_bottom_epsilon: float = 1.0

    def __post_init__(self):
        if self.zero_thresholds is None:
            self.zero_thresholds = {
                "rop": 0.02,
                "rpm": 5.0,
                "qpdm": 1.0,
                "spp": 1.0,
                "wob": 3.0,
                "torque": 1.0,
                "hook_load": 5.0,
                "bit_depth_slope": 0.02,
                "hook_load_slope": 0.1,
            }
        if self.positive_thresholds is None:
            self.positive_thresholds = {
                "rop": 0.03,
                "rpm": 8.0,
                "qpdm": 3.0,
                "spp": 2.0,
                "wob": 5.0,
                "torque": 2.0,
                "hook_load": 20.0,
            }


class WeakLabeler:
    def __init__(self, name: str, state_label: str, weight: float, evaluator):
        self.name = name
        self.state_label = state_label
        self.weight = weight
        self.evaluator = evaluator

    def vote(self, frame: SequentialFrame) -> LabelerVote | None:
        result = self.evaluator(frame)
        if result is None:
            return None
        score, reason = result
        if score <= 0:
            return None
        return LabelerVote(
            labeler_name=self.name,
            state_label=self.state_label,
            score=min(score, self.weight),
            reason=reason,
        )




class ConditionRuntime:
    def __init__(
        self,
        well_id: str,
        config: ConditionConfig,
        transition_csv_path: str | Path | None = None,
        *,
        state_labels: list[str] | None = None,
        labelers: list[WeakLabeler] | None = None,
        transition_costs: dict[tuple[str, str], float] | None = None,
        fallback_state: str | None = "Other.Complex",
    ):
        self.well_id = well_id
        self.config = config
        self.rop_estimator = RopEstimator(ema_alpha=config.ema_alpha)
        self.feature_window: deque[PreprocessedFrame] = deque(maxlen=config.feature_window_size)
        self.state_labels = list(state_labels) if state_labels is not None else STATE_LABELS
        self.fallback_state = fallback_state
        self.decoder = StateConstraintDecoder(
            self.state_labels, transition_csv_path, transition_costs=transition_costs
        )
        self.ema_values: dict[str, float] = {}
        self.labelers = labelers if labelers is not None else []
        self.sequential_history: list[SequentialFrame] = []
        self.encoder_history: list[EncoderFrameResult] = []
        self.prediction_history: list[ConditionPrediction | None] = []
        self.finalized_count = 0
        self.plot_count = 0

    def preprocess(self, frame) -> PreprocessedFrame:
        rop_estimate = self.rop_estimator.update(frame)
        return PreprocessedFrame(
            frame=frame,
            timestamp_epoch=frame.timestamp_datetime().timestamp(),
            delta_seconds=rop_estimate.delta_seconds,
            rop=rop_estimate.smoothed,
            flow=frame.qpdm,
            pump_output=frame.qpdm,
            hook_height=frame.bit_depth,
        )

    def sequentialize(self, preprocessed: PreprocessedFrame) -> SequentialFrame:
        self.feature_window.append(preprocessed)
        current_frame = preprocessed.frame
        numeric_values = {
            "depth": current_frame.depth,
            "bit_depth": current_frame.bit_depth,
            "wob": current_frame.wob,
            "rpm": current_frame.rpm,
            "qpdm": current_frame.qpdm,
            "torque": current_frame.torque,
            "spp": current_frame.spp,
            "mw_in": current_frame.mw_in,
            "hook_load": current_frame.hook_load,
            "rop": preprocessed.rop,
            "flow": preprocessed.flow,
            "pump_output": preprocessed.pump_output,
            "hook_height": preprocessed.hook_height,
        }
        features: dict[str, float | bool] = {}
        for name, value in numeric_values.items():
            prev_ema = self.ema_values.get(name, value)
            ema_value = self.config.ema_alpha * value + (1 - self.config.ema_alpha) * prev_ema
            self.ema_values[name] = ema_value
            features[f"{name}_raw"] = value
            features[f"{name}_ema"] = ema_value
            features[f"{name}_std"] = self._window_std(name)

        for name in ("depth", "bit_depth", "hook_load", "rop", "qpdm", "spp", "rpm"):
            features[f"{name}_slope"] = self._window_slope(name)

        features["near_bottom"] = abs(current_frame.depth - current_frame.bit_depth) < self.config.near_bottom_epsilon
        features["off_bottom"] = not features["near_bottom"]

        for name, threshold in self.config.zero_thresholds.items():
            base_name = name.replace("_slope", "")
            feature_name = name if name.endswith("_slope") else f"{base_name}_ema"
            features[f"{base_name}_is_zero"] = abs(float(features[feature_name])) <= threshold

        for name, threshold in self.config.positive_thresholds.items():
            features[f"{name}_is_positive"] = float(features[f"{name}_ema"]) >= threshold

        bit_depth_slope = float(features["bit_depth_slope"])
        hook_load_slope = float(features["hook_load_slope"])
        features["bit_depth_up"] = bit_depth_slope > self.config.zero_thresholds["bit_depth_slope"]
        features["bit_depth_down"] = bit_depth_slope < -self.config.zero_thresholds["bit_depth_slope"]
        features["bit_depth_flat"] = abs(bit_depth_slope) <= self.config.zero_thresholds["bit_depth_slope"]
        features["hook_load_up"] = hook_load_slope > self.config.zero_thresholds["hook_load_slope"]
        features["hook_load_down"] = hook_load_slope < -self.config.zero_thresholds["hook_load_slope"]
        features["hook_load_flat"] = abs(hook_load_slope) <= self.config.zero_thresholds["hook_load_slope"]

        return SequentialFrame(preprocessed=preprocessed, features=features, window_size=len(self.feature_window))

    def encode(self, sequential_frame: SequentialFrame) -> EncoderFrameResult:
        scores = {state_label: 1e-6 for state_label in self.state_labels}
        votes: list[LabelerVote] = []
        for labeler in self.labelers:
            vote = labeler.vote(sequential_frame)
            if vote is None:
                continue
            votes.append(vote)
            scores[vote.state_label] += vote.score

        if not votes and self.fallback_state in self.state_labels:
            scores[self.fallback_state] += 1.0

        total = sum(scores.values())
        normalized_scores = {state: score / total for state, score in scores.items()}
        return EncoderFrameResult(
            sequential_frame=sequential_frame,
            local_scores=scores,
            normalized_scores=normalized_scores,
            votes=votes,
        )

    def decode_and_finalize(self, encoded_frame: EncoderFrameResult) -> tuple[list[ConditionPrediction], ConditionPrediction]:
        self.sequential_history.append(encoded_frame.sequential_frame)
        self.encoder_history.append(encoded_frame)
        self.prediction_history.append(None)

        start_idx = max(0, len(self.encoder_history) - self.config.decoder_window_size)
        window_scores = [item.normalized_scores for item in self.encoder_history[start_idx:]]
        decoded_labels = self.decoder.decode(window_scores)
        for offset, state_label in enumerate(decoded_labels):
            history_idx = start_idx + offset
            self.prediction_history[history_idx] = self._build_prediction(history_idx, state_label)

        finalized_predictions: list[ConditionPrediction] = []
        freeze_until = start_idx
        while self.finalized_count < freeze_until:
            prediction = self.prediction_history[self.finalized_count]
            if prediction is not None:
                finalized_predictions.append(prediction)
            self.finalized_count += 1

        latest_prediction = self.prediction_history[-1]
        if latest_prediction is None:
            latest_prediction = self._build_prediction(len(self.prediction_history) - 1, "Other.Complex")
            self.prediction_history[-1] = latest_prediction

        self._maybe_plot()
        return finalized_predictions, latest_prediction

    def finalize_remaining(self) -> list[ConditionPrediction]:
        final_predictions: list[ConditionPrediction] = []
        while self.finalized_count < len(self.prediction_history):
            prediction = self.prediction_history[self.finalized_count]
            if prediction is not None:
                final_predictions.append(prediction)
            self.finalized_count += 1
        return final_predictions

    def _build_prediction(self, frame_index: int, state_label: str) -> ConditionPrediction:
        encoded = self.encoder_history[frame_index]
        frame = encoded.sequential_frame.preprocessed.frame
        sorted_candidates = sorted(
            encoded.normalized_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        candidate_labels = [label for label, _ in sorted_candidates[:3]]
        confidence = dict(sorted_candidates).get(state_label, 0.0)
        return ConditionPrediction(
            timestamp_text=frame.timestamp_text(),
            state_label=state_label,
            coarse_label=coarse_label_of(state_label),
            confidence=confidence,
            candidate_labels=candidate_labels,
            rule_hits=[vote.labeler_name for vote in encoded.votes if vote.state_label == state_label],
            raw_score=encoded.local_scores.get(state_label, 0.0),
            frame_index=frame_index,
            metadata={
                "depth": frame.depth,
                "bit_depth": frame.bit_depth,
                "hook_load": frame.hook_load,
                "rop": encoded.sequential_frame.preprocessed.rop,
            },
        )

    def _window_values(self, field_name: str) -> list[float]:
        values = []
        for frame in self.feature_window:
            if hasattr(frame, field_name):
                values.append(float(getattr(frame, field_name)))
            else:
                values.append(float(getattr(frame.frame, field_name)))
        return values

    def _window_slope(self, field_name: str) -> float:
        if len(self.feature_window) < 2:
            return 0.0
        first = self.feature_window[0]
        last = self.feature_window[-1]
        if hasattr(first, field_name):
            first_value = float(getattr(first, field_name))
            last_value = float(getattr(last, field_name))
        else:
            first_value = float(getattr(first.frame, field_name))
            last_value = float(getattr(last.frame, field_name))
        delta_time = max(last.timestamp_epoch - first.timestamp_epoch, 1.0)
        return (last_value - first_value) / delta_time

    def _window_std(self, field_name: str) -> float:
        values = self._window_values(field_name)
        if len(values) <= 1:
            return 0.0
        mean_value = sum(values) / len(values)
        variance = sum((value - mean_value) ** 2 for value in values) / len(values)
        return math.sqrt(variance)

    def _maybe_plot(self) -> None:
        interval = self.config.decoder_window_size if self.config.post_interval == 0 else self.config.post_interval
        if interval == -1 or interval <= 0:
            return
        if len(self.prediction_history) < 2:
            return
        if len(self.prediction_history) % interval != 0:
            return

        start_idx = max(0, len(self.prediction_history) - self.config.decoder_window_size)
        sequential_frames = self.sequential_history[start_idx:]
        predictions = [item for item in self.prediction_history[start_idx:] if item is not None]
        if len(sequential_frames) != len(predictions):
            return

        latest_timestamp = sequential_frames[-1].preprocessed.frame.timestamp_text().replace(":", "-").replace(" ", "_")
        figure_dir = Path(getattr(GlobalVar, "FIGURE_DIR", "./figures")) / self.well_id
        figure_path = figure_dir / f"depth-hookload-{len(self.prediction_history):06d}-{latest_timestamp}.png"
        plot_depth_hookload_window(
            output_path=figure_path,
            sequential_frames=sequential_frames,
            predictions=predictions,
            well_id=self.well_id,
        )
        self.plot_count += 1
