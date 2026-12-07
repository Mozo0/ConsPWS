from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from func.condition_rules import ConditionConfig, ConditionRuntime, WeakLabeler
from func.frame_data import FrameDataValue
from func.synthetic_data import SyntheticDataset, WeakLabeler as SpecWeakLabeler


def raw_attrs(frame: FrameDataValue) -> dict[str, float]:
    return {
        "wob": frame.wob,
        "rpm": frame.rpm,
        "qpdm": frame.qpdm,
        "torque": frame.torque,
        "spp": frame.spp,
        "hook_load": frame.hook_load,
    }


def build_labelers(dataset: SyntheticDataset) -> list[WeakLabeler]:
    """Wrap serializable synthetic weak-labeler specs into runtime labelers."""
    labelers: list[WeakLabeler] = []
    for spec in dataset.rules:
        evaluator = SpecWeakLabeler(spec)

        def vote_fn(frame, _evaluator=evaluator):
            result = _evaluator.evaluate(raw_attrs(frame.preprocessed.frame))
            if result is None:
                return None
            score, reason = result
            if score <= 0:
                return None
            return score, reason

        labelers.append(WeakLabeler(spec.name, spec.state_label, spec.weight, vote_fn))
    return labelers


def build_transition_costs(
    labels: list[str],
    edges: list[tuple[str, str]],
    stay_cost: float = 0.1,
    edge_cost: float = 0.1,
    forbid_cost: float = 12.0,
) -> dict[tuple[str, str], float]:
    """Undirected transition graph -> cost table for the constrained decoder."""
    edge_set: set[tuple[str, str]] = set()
    for src, dst in edges:
        edge_set.add((src, dst))
        edge_set.add((dst, src))
    costs: dict[tuple[str, str], float] = {}
    for src in labels:
        for dst in labels:
            if src == dst:
                costs[(src, dst)] = stay_cost
            elif (src, dst) in edge_set:
                costs[(src, dst)] = edge_cost
            else:
                costs[(src, dst)] = forbid_cost
    return costs


def build_runtime(
    dataset: SyntheticDataset,
    decoder_window_size: int,
    edges: list[tuple[str, str]] | None = None,
) -> ConditionRuntime:
    labels = [state.name for state in dataset.states]
    labelers = build_labelers(dataset)
    if edges is None:
        edges = dataset.edges
    transition_costs = build_transition_costs(labels, edges)
    return ConditionRuntime(
        well_id=f"syn-{dataset.name}",
        config=ConditionConfig(
            decoder_window_size=decoder_window_size,
            post_interval=-1,
        ),
        transition_csv_path=None,
        state_labels=labels,
        labelers=labelers,
        transition_costs=transition_costs,
        fallback_state=None,
    )


def replay(dataset: SyntheticDataset, runtime: ConditionRuntime) -> list:
    for row in dataset.frames:
        frame = FrameDataValue.from_internal_dict(row)
        preprocessed = runtime.preprocess(frame)
        sequential = runtime.sequentialize(preprocessed)
        encoded = runtime.encode(sequential)
        runtime.decode_and_finalize(encoded)
    runtime.finalize_remaining()
    return [p for p in runtime.prediction_history if p is not None]


def compute_metrics(expected: list[str], actual: list[str]) -> dict:
    total = len(expected)
    matched = sum(1 for e, a in zip(expected, actual) if e == a)
    per_state: dict[str, dict[str, int]] = {}
    for e, a in zip(expected, actual):
        entry = per_state.setdefault(e, {"total": 0, "matched": 0})
        entry["total"] += 1
        if e == a:
            entry["matched"] += 1

    gt_segments: list[tuple[str, int, int]] = []
    start = 0
    for i in range(1, total + 1):
        if i == total or expected[i] != expected[start]:
            gt_segments.append((expected[start], start, i - 1))
            start = i
    pred_segments: list[tuple[str, int, int]] = []
    start = 0
    for i in range(1, total + 1):
        if i == total or actual[i] != actual[start]:
            pred_segments.append((actual[start], start, i - 1))
            start = i

    def segment_iou(a: tuple[str, int, int], b: tuple[str, int, int]) -> float:
        inter = max(0, min(a[2], b[2]) - max(a[1], b[1]) + 1)
        union = max(1, max(a[2], b[2]) - min(a[1], b[1]) + 1)
        return inter / union

    ious = []
    for gt in gt_segments:
        candidates = [p for p in pred_segments if p[0] == gt[0]]
        if candidates:
            ious.append(max(segment_iou(gt, p) for p in candidates))
        else:
            ious.append(0.0)
    segment_iou_mean = sum(ious) / len(ious) if ious else 0.0

    return {
        "matched": matched,
        "total": total,
        "accuracy": round(matched / total, 4) if total else 0.0,
        "segment_iou": round(segment_iou_mean, 4),
        "per_state": per_state,
    }


def write_predictions_csv(dataset: SyntheticDataset, predictions: list, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["frame_index", "timestamp", "expected_state", "state_label", "coarse_label", "confidence"])
        for idx, (row, pred) in enumerate(zip(dataset.frames, predictions)):
            writer.writerow(
                [
                    idx,
                    f"{row['date']} {row['time']}",
                    row["expected_state"],
                    pred.state_label,
                    pred.coarse_label,
                    round(pred.confidence, 6),
                ]
            )


def plot_per_state(metrics: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    states = sorted(metrics["per_state"].keys())
    accs = [
        metrics["per_state"][s]["matched"] / metrics["per_state"][s]["total"]
        for s in states
    ]
    counts = [metrics["per_state"][s]["total"] for s in states]
    fig, ax = plt.subplots(figsize=(max(6, len(states) * 0.8), 4))
    bars = ax.bar(states, accs, color="#1b9e77")
    for bar, count, acc in zip(bars, counts, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{acc:.2f}\n(n={count})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("exact-match accuracy")
    ax.set_title(f"synthetic per-state accuracy (exact={metrics['accuracy']:.3f})")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)






