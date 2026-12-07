"""PAMAP2 protocol graph built independently of label statistics.

The graph follows the published activity order and is intentionally
incomplete, so the soft variant can recover omitted routes.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch


from func.pamap2 import ACTIVITY_NAMES, load_subject, window_features
from func.pws_model import (build_transition_mask, fit_and_decode,
                             matched_stay_from_mask)
from func.pamap2_experiment import (DEFAULT_CAL_SUBJECTS, DEFAULT_EVAL_SUBJECTS,
                                   STATES, calibration_mask, exact_acc,
                                   majority_vote, perturb_rules, search_rules,
                                   vote_matrix, with_prior_fallback,
                                   zscore_by_subject, load_subjects)

PROTOCOL_ORDER = [1, 2, 3, 17, 16, 12, 13, 4, 7, 6, 5, 24]


def protocol_mask(self_loops: bool = True) -> torch.Tensor:
    """Graph built from the protocol order only (no label statistics)."""
    idx = {s: i for i, s in enumerate(STATES)}
    edges = []
    for a, b in zip(PROTOCOL_ORDER[:-1], PROTOCOL_ORDER[1:]):
        if a in idx and b in idx:
            edges.append((idx[a], idx[b]))
            edges.append((idx[b], idx[a]))
    return build_transition_mask(len(STATES), edges, self_loops=self_loops)


def full_mask() -> torch.Tensor:
    n = len(STATES)
    return build_transition_mask(n, [(i, j) for i in range(n) for j in range(n) if i != j],
                                 self_loops=True)


def perturb(mask: torch.Tensor, mode: str, frac: float, seed: int = 0) -> torch.Tensor:
    rng = random.Random(seed)
    out = mask.clone()
    n = mask.shape[0]
    off = [(i, j) for i in range(n) for j in range(n) if i != j]
    if mode == "delete":
        existing = [(i, j) for i, j in off if bool(out[i, j])]
        k = max(1, int(round(len(existing) * frac)))
        for i, j in rng.sample(existing, min(k, len(existing))):
            out[i, j] = False
    elif mode == "add":
        missing = [(i, j) for i, j in off if not bool(out[i, j])]
        k = max(1, int(round(len(missing) * frac)))
        for i, j in rng.sample(missing, min(k, len(missing))):
            out[i, j] = True
    return out


def gt_violation(labels: list, mask: torch.Tensor) -> float:
    idx = {s: i for i, s in enumerate(STATES)}
    n_tr = n_viol = 0
    for a, b in zip(labels[:-1], labels[1:]):
        n_tr += 1
        if not bool(mask[idx[a], idx[b]]):
            n_viol += 1
    return n_viol / max(n_tr, 1)




