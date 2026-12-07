from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from func.condition_types import COARSE_COLOR_FAMILIES, ConditionPrediction, SequentialFrame


def _state_color(state_label: str) -> str:
    coarse_label = state_label.split(".", 1)[0]
    return COARSE_COLOR_FAMILIES.get(coarse_label, {}).get(state_label, "#333333")


def plot_depth_hookload_window(
    output_path: str | Path,
    sequential_frames: list[SequentialFrame],
    predictions: list[ConditionPrediction],
    well_id: str,
) -> None:
    if len(sequential_frames) < 2 or len(sequential_frames) != len(predictions):
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 10))
    hook_loads = [item.preprocessed.frame.hook_load for item in sequential_frames]
    depths = [item.preprocessed.frame.depth for item in sequential_frames]

    for idx in range(1, len(sequential_frames)):
        color = _state_color(predictions[idx].state_label)
        ax.plot(
            [hook_loads[idx - 1], hook_loads[idx]],
            [depths[idx - 1], depths[idx]],
            color=color,
            linewidth=2.0,
        )

    ax.set_title(f"Well {well_id} Depth-HookLoad Condition Trace")
    ax.set_xlabel("Hook Load")
    ax.set_ylabel("Depth")
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    legend_handles = []
    seen = set()
    for prediction in predictions:
        if prediction.state_label in seen:
            continue
        seen.add(prediction.state_label)
        legend_handles.append(
            plt.Line2D([0], [0], color=_state_color(prediction.state_label), lw=2, label=prediction.state_label)
        )
    if legend_handles:
        ax.legend(handles=legend_handles, loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
