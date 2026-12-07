from __future__ import annotations

import csv
import math
from pathlib import Path


class StateConstraintDecoder:
    def __init__(
        self,
        state_labels: list[str],
        transition_csv_path: str | Path | None = None,
        transition_costs: dict[tuple[str, str], float] | None = None,
    ):
        self.state_labels = list(state_labels)
        self.state_index = {label: idx for idx, label in enumerate(self.state_labels)}
        if transition_costs is not None:
            nested = {label: {} for label in self.state_labels}
            for (src, dst), cost in transition_costs.items():
                if src in nested:
                    nested[src][dst] = cost
            self.transition_costs = nested
        else:
            self.transition_costs = self._load_transition_costs(transition_csv_path)

    def _load_transition_costs(self, transition_csv_path: str | Path):
        costs = {
            from_state: {to_state: 12.0 for to_state in self.state_labels}
            for from_state in self.state_labels
        }
        path = Path(transition_csv_path)
        with path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                from_state = row["from_state"]
                to_state = row["to_state"]
                cost = float(row["cost"])
                if from_state not in costs or to_state not in costs[from_state]:
                    continue
                costs[from_state][to_state] = cost
        return costs

    def decode(self, local_score_history: list[dict[str, float]]) -> list[str]:
        if not local_score_history:
            return []

        num_states = len(self.state_labels)
        num_frames = len(local_score_history)
        dp = [[-math.inf] * num_states for _ in range(num_frames)]
        back_ptr = [[0] * num_states for _ in range(num_frames)]

        for state_idx, state_label in enumerate(self.state_labels):
            dp[0][state_idx] = math.log(max(local_score_history[0].get(state_label, 1e-9), 1e-9))

        for frame_idx in range(1, num_frames):
            frame_scores = local_score_history[frame_idx]
            for state_idx, state_label in enumerate(self.state_labels):
                local_gain = math.log(max(frame_scores.get(state_label, 1e-9), 1e-9))
                best_prev_score = -math.inf
                best_prev_idx = 0
                for prev_idx, prev_label in enumerate(self.state_labels):
                    transition_penalty = self.transition_costs[prev_label][state_label]
                    candidate_score = dp[frame_idx - 1][prev_idx] + local_gain - transition_penalty
                    if candidate_score > best_prev_score:
                        best_prev_score = candidate_score
                        best_prev_idx = prev_idx
                dp[frame_idx][state_idx] = best_prev_score
                back_ptr[frame_idx][state_idx] = best_prev_idx

        best_last_idx = max(range(num_states), key=lambda idx: dp[-1][idx])
        decoded_indices = [best_last_idx]
        for frame_idx in range(num_frames - 1, 0, -1):
            decoded_indices.append(back_ptr[frame_idx][decoded_indices[-1]])
        decoded_indices.reverse()
        return [self.state_labels[idx] for idx in decoded_indices]
