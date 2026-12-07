"""PAMAP2 leave-one-subject-out evaluation with a protocol-order graph.

For each held-out subject, rules and the class prior come from the
remaining subjects, and the support graph follows the published order.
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


from func.pamap2 import load_subject, window_features
from func.pws_model import (build_transition_mask, fit_and_decode,
                             matched_stay_from_mask)
from func.pamap2_experiment import (STATES, calibration_mask, exact_acc,
                                   majority_vote, perturb_rules, search_rules,
                                   vote_matrix, with_prior_fallback)
from func.pamap2_protocol import full_mask, gt_violation, perturb, protocol_mask

SUBJECTS = [f"subject{i}" for i in range(101, 109)]
FEATURE_CACHE = Path("data/pamap2/cache")


def load_features(data_dir: Path, name: str, win: int, step: int):
    """Window features with an on-disk cache (data/ is gitignored)."""
    FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    cache = FEATURE_CACHE / f"feat_{win}_{step}_{name}.npz"
    if cache.exists():
        blob = np.load(cache, allow_pickle=True)
        return blob["feats"], list(blob["labels"])
    df = load_subject(data_dir / f"{name}.dat")
    feats, labels, _ = window_features(df, win=win, step=step)
    np.savez_compressed(cache, feats=feats, labels=np.array(labels))
    return feats, labels


def zscore(feats: np.ndarray) -> np.ndarray:
    return (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-9)


def wilcoxon_p(diffs: list) -> float:
    try:
        from scipy.stats import wilcoxon
        arr = np.asarray(diffs, dtype=float)
        if np.allclose(arr, 0.0):
            return 1.0
        return float(wilcoxon(arr).pvalue)
    except Exception:
        return float("nan")




