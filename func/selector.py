"""Label-free diagnostics for choosing among PWS, Diag, Hard, and Soft.

The selector never reads reference labels.  It inspects a decoded reference
path (the dwell-only path, or the majority path) and the supplied graph:

* short excursions that return to the previous state -> Diag has headroom;
* forbidden transitions whose destination is unreachable -> Hard can block
  them, unless they are long forward coverage gaps;
* long forward gaps in a directed process graph -> Soft has headroom;
* long unreachable runs in a cyclic graph -> the graph is likely incomplete,
  so Soft is the safer hedge;
* a majority path that is already graph-consistent while Diag collapses to
  very few switches -> the dwell prior is over-smoothing, so PWS is safer.

The output is a qualitative choice, not a calibrated accuracy prediction.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import torch


def reachability(mask: torch.Tensor) -> torch.Tensor:
    """Transitive closure of the allowed-edge graph (self-loops included)."""
    mask = torch.as_tensor(mask, dtype=torch.bool)
    L = mask.shape[0]
    reach = mask.clone()
    for k in range(L):
        reach = reach | (reach[:, k][:, None] & reach[k][None, :])
    return reach


def topo_levels(mask: torch.Tensor) -> tuple[bool, list[int] | None]:
    """Kahn topological sort ignoring self-loops; returns (is_dag, levels)."""
    L = mask.shape[0]
    adj = mask.clone()
    adj.fill_diagonal_(False)
    indeg = adj.sum(dim=0).tolist()
    ready = [i for i in range(L) if indeg[i] == 0]
    order = []
    while ready:
        i = ready.pop()
        order.append(i)
        for j in range(L):
            if bool(adj[i, j]):
                indeg[j] -= 1
                if indeg[j] == 0:
                    ready.append(j)
    if len(order) != L:
        return False, None
    level = [0] * L
    for i in order:
        for j in range(L):
            if bool(adj[i, j]):
                level[j] = max(level[j], level[i] + 1)
    return True, level


def run_lengths(path: torch.Tensor) -> list[tuple[int, int, int]]:
    """(start, length, state) for each constant run of a path."""
    if len(path) == 0:
        return []
    out = []
    start = 0
    for t in range(1, len(path) + 1):
        if t == len(path) or int(path[t]) != int(path[start]):
            out.append((start, t - start, int(path[start])))
            start = t
    return out


def majority_path(votes: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(votes.shape[0], dtype=torch.long)
    for t in range(votes.shape[0]):
        row = votes[t][votes[t] >= 0]
        if len(row):
            out[t] = int(torch.bincount(row).argmax())
    return out


@dataclass
class StructuralFeatures:
    frames: int
    switches: int
    jitter: int
    jitter_rate: float
    forbidden: int
    unreachable: int
    long_forbidden: int
    short_forbidden: int
    long_forbidden_frames: int
    short_forbidden_frames: int
    unreachable_frames: int
    mean_forbidden_run: float
    mean_margin: float
    is_dag: bool
    backward_frames: int
    forward_frames: int
    lateral_frames: int
    graph_edges: int
    mean_out: float
    eligible_added_frames: int = 0
    has_expert_order: bool = False
    mean_rule_accuracy: float | None = None
    majority_switches: int = 0
    majority_jitter_rate: float = 0.0
    majority_forbidden: int = 0
    majority_long_forbidden_frames: int = 0
    majority_short_forbidden_frames: int = 0
    majority_mean_margin: float = 0.0
    path_majority_agreement: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def structural_features(
    path: torch.Tensor,
    votes: torch.Tensor,
    mask: torch.Tensor,
    reach: torch.Tensor | None = None,
    state_order: list[int] | None = None,
    with_majority: bool = True,
) -> StructuralFeatures:
    """Compute label-free path/graph diagnostics."""
    mask = torch.as_tensor(mask, dtype=torch.bool)
    if reach is None:
        reach = reachability(mask)
    runs = run_lengths(path)
    run_at = {start: length for start, length, _ in runs}
    switches = max(0, len(runs) - 1)
    jitter = sum(
        1 for k in range(1, len(runs) - 1)
        if runs[k][1] <= 3 and runs[k - 1][2] == runs[k + 1][2]
    )
    is_dag, level = topo_levels(mask)
    has_expert_order = state_order is not None
    if state_order is not None:
        rank = {s: i for i, s in enumerate(state_order)}
        level = [rank[s] for s in range(mask.shape[0])]
    forbidden = []
    unreachable = []
    long_forbidden = []
    short_forbidden = []
    margins = []
    backward = forward = lateral = 0
    for t in range(1, len(path)):
        a, b = int(path[t - 1]), int(path[t])
        if a == b or bool(mask[a, b]):
            continue
        run_len = run_at.get(t, 1)
        forbidden.append((t, a, b, run_len))
        if not bool(reach[a, b]):
            unreachable.append((t, a, b, run_len))
        if run_len > 10:
            long_forbidden.append((t, a, b, run_len))
        else:
            short_forbidden.append((t, a, b, run_len))
        if level is not None and (is_dag or has_expert_order):
            if level[b] < level[a]:
                backward += run_len
            elif level[b] > level[a]:
                forward += run_len
            else:
                lateral += run_len
        active = votes[t][votes[t] >= 0]
        if len(active):
            margins.append(
                (int((active == b).sum()) - int((active == a).sum())) / len(active)
            )
    features = StructuralFeatures(
        frames=len(path),
        switches=switches,
        jitter=jitter,
        jitter_rate=round(jitter / max(1, switches), 4),
        forbidden=len(forbidden),
        unreachable=len(unreachable),
        long_forbidden=len(long_forbidden),
        short_forbidden=len(short_forbidden),
        long_forbidden_frames=int(sum(x[3] for x in long_forbidden)),
        short_forbidden_frames=int(sum(x[3] for x in short_forbidden)),
        unreachable_frames=int(sum(x[3] for x in unreachable)),
        mean_forbidden_run=round(
            float(np.mean([x[3] for x in forbidden])) if forbidden else 0.0, 3
        ),
        mean_margin=round(float(np.mean(margins)) if margins else 0.0, 4),
        is_dag=bool(is_dag),
        backward_frames=backward,
        forward_frames=forward,
        lateral_frames=lateral,
        graph_edges=int(mask.sum()),
        mean_out=round(float(mask.sum(dim=1).float().mean()), 2),
        has_expert_order=has_expert_order,
    )
    if with_majority:
        mp = majority_path(votes)
        mf = structural_features(
            mp, votes, mask, reach, state_order, with_majority=False
        )
        features.majority_switches = mf.switches
        features.majority_jitter_rate = mf.jitter_rate
        features.majority_forbidden = mf.forbidden
        features.majority_long_forbidden_frames = mf.long_forbidden_frames
        features.majority_short_forbidden_frames = mf.short_forbidden_frames
        features.majority_mean_margin = mf.mean_margin
        features.path_majority_agreement = round(
            float((path == mp).float().mean()), 4
        )
    return features


def select_algorithm(
    f: StructuralFeatures,
    confidence: str = "medium",
    mean_rule_accuracy: float | None = None,
) -> str:
    """Qualitative four-way selection from structural diagnostics.

    ``confidence`` is the expert's confidence in the supplied graph.  It is
    used only to resolve the ambiguous case of long unreachable runs in a
    cyclic graph: a low-confidence graph is treated as a coverage gap (Soft),
    a high-confidence graph as a path error (Hard).

    The DAG saturation guard uses ``mean_margin`` (and optionally the
    label-free EM mean accuracy): when backward errors cover more than 40% of
    the path and the backward transitions are near-unanimous (mean margin >
    0.90) or the rules are weak, blocking backward transitions can also block
    forward progress, so the selector falls back to Diag/PWS.
    """
    if confidence not in ("high", "medium", "low"):
        raise ValueError("confidence must be high, medium, or low")
    has_temporal_signal = f.jitter_rate > 0.05 or f.switches >= 2

    if (f.majority_switches > 0 and f.frames >= 500
            and f.jitter_rate <= 0.02 and f.majority_jitter_rate > 0.40
            and f.switches <= 35):
        if f.majority_forbidden <= 5:
            return "PWS"
        if (f.majority_long_forbidden_frames == 0
                and f.majority_forbidden <= 60):
            return "PWS"
        if (f.majority_long_forbidden_frames < 150
                and f.majority_forbidden <= 200
                and f.majority_mean_margin < 0.85):
            return "PWS"
        if (f.majority_mean_margin < 0.85
                and f.long_forbidden_frames > 300):
            return "PWS"
        if (f.switches <= 25
                and f.path_majority_agreement < 0.35
                and f.long_forbidden_frames > 0.30 * f.frames):
            return "PWS"
        if (f.majority_forbidden <= 160
                and f.majority_short_forbidden_frames >= 300
                and f.majority_long_forbidden_frames >= 0.22 * f.frames):
            return "PWS"
    if (f.majority_switches > 0 and f.frames >= 500
            and f.jitter_rate <= 0.02 and f.majority_jitter_rate > 0.40
            and 0.20 * f.frames <= f.long_forbidden_frames < 300
            and f.switches <= 25):
        return "PWS"
    if (f.majority_switches > 0 and f.frames >= 500
            and f.jitter_rate <= 0.02 and f.majority_jitter_rate > 0.40
            and f.long_forbidden_frames == 0
            and f.majority_long_forbidden_frames >= 0.30 * f.frames
            and f.switches <= 25):
        return "PWS"

    if f.forbidden == 0:
        if 3.5 <= f.mean_out <= 4.5 and f.jitter_rate <= 0.02:
            return "Soft"
        return "Diag" if has_temporal_signal else "PWS"

    if f.is_dag:
        if f.forward_frames > 0.10 * f.frames:
            return "Soft"
        if f.backward_frames > 0:
            weak_rules = (
                mean_rule_accuracy is not None and mean_rule_accuracy < 0.65
            )
            saturated_consensus = f.mean_margin > 0.90
            if (f.backward_frames > 0.40 * f.frames
                    and (saturated_consensus or weak_rules)):
                return "Diag" if has_temporal_signal else "PWS"
            if confidence == "low" and f.long_forbidden_frames > 0.20 * f.frames:
                return "Soft"
            return "Hard"

    if f.has_expert_order and f.forbidden > 0:
        if f.forward_frames > 0.10 * f.frames and f.unreachable > 0:
            return "Soft"
        if f.backward_frames > 0:
            return "Hard"

    if (not f.is_dag) and f.unreachable > 0 and f.graph_edges <= 20:
        if f.mean_margin > 0.99:
            return "Diag" if has_temporal_signal else "PWS"
        if f.mean_margin > 0.88 or f.mean_margin < 0.55:
            return "Soft"
        return "Diag" if has_temporal_signal else "PWS"

    if (f.mean_out >= 3.5 and f.long_forbidden_frames >= 0.50 * f.frames
            and f.short_forbidden_frames == 0 and f.mean_margin <= 0.55):
        return "Soft"

    if (0.03 * f.frames <= f.long_forbidden_frames <= 0.10 * f.frames
            and f.short_forbidden_frames >= 0.50 * f.long_forbidden_frames
            and f.mean_margin >= 0.95):
        return "Diag"

    if (f.mean_out >= 4.25 and f.mean_margin <= 0.55
            and f.long_forbidden_frames < 0.30 * f.frames
            and f.short_forbidden_frames > 0.10 * f.long_forbidden_frames):
        return "Diag"

    if f.unreachable > 0:
        if confidence == "high":
            return "Hard"
        if f.long_forbidden_frames > f.short_forbidden_frames:
            return "Soft"

    if f.forbidden > 0 and (
        f.unreachable == 0 or f.short_forbidden_frames >= f.long_forbidden_frames
    ):
        return "Hard"
    return "Diag" if has_temporal_signal else "PWS"
