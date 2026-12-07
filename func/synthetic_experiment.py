from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from func.synthetic_votes import build_runtime, compute_metrics, replay
from func.frame_data import FrameDataValue
from func.pws_model import build_transition_mask, fit_and_decode
from func.synthetic_data import SyntheticDataset


def perturb_edges(
    dataset: SyntheticDataset,
    frac: float,
    mode: str,
    seed: int,
) -> list[tuple[str, str]]:
    """Perturb the expert transition graph (delete/add a fraction of edges)."""
    rng = random.Random(seed)
    labels = [state.name for state in dataset.states]
    undirected = {tuple(sorted((a, b))) for a, b in dataset.edges}
    if mode == "delete":
        targets = sorted(undirected)
        rng.shuffle(targets)
        remove_count = int(round(frac * len(targets)))
        for pair in targets[:remove_count]:
            undirected.discard(pair)
    elif mode == "add":
        all_pairs = {
            tuple(sorted((a, b))) for a in labels for b in labels if a != b
        }
        candidates = sorted(all_pairs - undirected)
        rng.shuffle(candidates)
        add_count = int(round(frac * len(candidates)))
        for pair in candidates[:add_count]:
            undirected.add(pair)
    return sorted(undirected)


def build_vote_matrix(dataset: SyntheticDataset, decoder_window_size: int) -> tuple[torch.Tensor, list[str]]:
    """Re-run rule encoding (A-track hard votes) and return (T, M) vote matrix."""
    runtime = build_runtime(dataset, decoder_window_size)
    labels = [state.name for state in dataset.states]
    label_index = {label: idx for idx, label in enumerate(labels)}
    votes = torch.full((len(dataset.frames), len(dataset.rules)), -1, dtype=torch.long)
    for t, row in enumerate(dataset.frames):
        frame = FrameDataValue.from_internal_dict(row)
        preprocessed = runtime.preprocess(frame)
        sequential = runtime.sequentialize(preprocessed)
        encoded = runtime.encode(sequential)
        for vote in encoded.votes:
            j = next(
                (j for j, spec in enumerate(dataset.rules) if spec.name == vote.labeler_name),
                None,
            )
            if j is not None and vote.state_label in label_index:
                votes[t, j] = label_index[vote.state_label]
    return votes, labels


def f1_macro(expected: list[str], actual: list[str]) -> float:
    labels = sorted(set(expected))
    f1s = []
    for label in labels:
        tp = sum(1 for e, a in zip(expected, actual) if e == label and a == label)
        fp = sum(1 for e, a in zip(expected, actual) if e != label and a == label)
        fn = sum(1 for e, a in zip(expected, actual) if e == label and a != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
    return round(sum(f1s) / len(f1s), 4) if f1s else 0.0


def evaluate_method(
    dataset: SyntheticDataset,
    votes: torch.Tensor,
    transition_mask: torch.Tensor,
    method: str,
    args,
    edges: list[tuple[str, str]] | None = None,
) -> dict:
    expected = [row["expected_state"] for row in dataset.frames]
    labels = [state.name for state in dataset.states]
    if method == "a":
        predictions = replay(
            dataset,
            build_runtime(dataset, args.decoder_window_size, edges=edges),
        )
        actual = [p.state_label for p in predictions]
    else:
        accuracy_min = args.accuracy_min
        if accuracy_min is None and method == "b3":
            accuracy_min = 1.0 / len(labels) + 0.05
        path, model = fit_and_decode(
            votes,
            transition_mask,
            method=method,
            iterations=args.iterations,
            tau_start=args.tau_start,
            tau_end=args.tau_end,
            accuracy_min=accuracy_min,
            stay_prob=args.stay_prob,
            forbidden_prob=args.forbidden_prob,
            learn_forbidden=args.learn_forbidden,
            forbidden_lr=args.forbidden_lr,
            learn_transitions=args.learn_transitions,
            pairwise_dep=args.pairwise_dep,
            dep_lr=args.dep_lr,
            schedule=args.schedule,
            anneal_axis=args.anneal_axis,
            seed=args.seed,
            verbose=args.verbose,
        )
        actual = [labels[idx] for idx in path.tolist()]
    metrics = compute_metrics(expected, actual)
    metrics["f1_macro"] = f1_macro(expected, actual)
    if method != "a":
        p_emit, acc = model.labeler_probs()
        metrics["mean_accuracy"] = round(float(acc.mean()), 4)
        metrics["mean_p_emit"] = round(float(p_emit.mean()), 4)
        metrics["dead_labelers"] = int((p_emit < 0.01).sum())
    return metrics






