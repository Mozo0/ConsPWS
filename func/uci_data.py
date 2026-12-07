"""Public-domain selection audit on UCI HAR.

UCI HAR provides 561 window features, six activity labels, and subject IDs.
The experiment order is a six-activity cycle:
    standing -> sitting -> laying -> walking -> downstairs -> upstairs -> standing
We use this as a sparse process graph (no per-frame labels in graph
construction). Rules are searched on the other subjects' features/labels.

Graph conditions:
  bi   : bidirectional cycle edges
  dir  : directed cycle (backward transitions forbidden; Soft may recover)
  full : no transition constraint (Diag/Hard/Soft coincide)
  missing : remove one true forward edge (Soft may recover)
  wrong_closure : replace the terminal upstairs->standing edge with
                  upstairs->downstairs (a wrong closed cycle)
  wrong_closure_strong : additionally remove standing->sitting

The LF modes are:
  base        : rules searched on calibration subjects
  threshold   : independent threshold perturbation (rule_noise)
  correlated  : shared per-feature threshold perturbation
  weak        : keep only single-condition (lower-tier) rules
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

import func.pamap2_experiment as rpe
from func.selector import (
    reachability,
    select_algorithm,
    structural_features,
)
from func.pws_model import build_transition_mask, fit_and_decode

torch.set_num_threads(1)
ACT = [1, 2, 3, 4, 5, 6]
ORDER = [5, 4, 6, 1, 3, 2]  # standing, sitting, laying, walking, downstairs, upstairs
STATE_ORDER = [ACT.index(a) for a in ORDER]


def load_split(base: Path, split: str):
    x = np.loadtxt(base / split / f"X_{split}.txt", dtype=np.float64)
    y = np.loadtxt(base / split / f"y_{split}.txt", dtype=int)
    s = np.loadtxt(base / split / f"subject_{split}.txt", dtype=int)
    return x, y, s


def cycle_mask(mode: str) -> torch.Tensor:
    n = len(ACT)
    if mode == "full":
        return torch.ones(n, n, dtype=torch.bool)
    idx = {a: i for i, a in enumerate(ACT)}
    edges = []
    for a, b in zip(ORDER, ORDER[1:] + ORDER[:1]):
        edges.append((idx[a], idx[b]))
        if mode == "bi":
            edges.append((idx[b], idx[a]))
    if mode == "missing":
        edges = [e for e in edges if e != (idx[1], idx[3])]
    elif mode == "wrong_closure":
        edges = [e for e in edges if e != (idx[2], idx[5])]
        edges.append((idx[2], idx[3]))
    elif mode == "wrong_closure_strong":
        edges = [e for e in edges
                 if e not in ((idx[2], idx[5]), (idx[5], idx[4]))]
        edges.append((idx[2], idx[3]))
    return build_transition_mask(n, edges)


def perturb_rules_correlated(rules: dict, scale: float,
                             rng: random.Random) -> dict:
    """Threshold noise shared by all rules that use the same feature.

    This creates correlated LF errors rather than independent threshold
    jitter: when a feature band moves, every rule using that feature moves
    with it.  No target-subject labels are involved.
    """
    if scale <= 0:
        return rules
    factors: dict[int, tuple[float, float]] = {}
    out = {}
    for st, rule_list in rules.items():
        out[st] = []
        for conds in rule_list:
            new_conds = []
            for j, lo, hi in conds:
                if j not in factors:
                    factors[j] = (
                        1.0 + rng.uniform(-scale, scale),
                        1.0 + rng.uniform(-scale, scale),
                    )
                f1, f2 = factors[j]
                new_conds.append((j, lo * f1, hi * f2))
            out[st].append(new_conds)
    return out


def rules_for(cal_x, cal_y, progress: float, lf_mode: str = "threshold"):
    old = rpe.STATES
    rpe.STATES = list(ACT)
    try:
        rules = rpe.search_rules(cal_x, cal_y, random.Random(0))
        if lf_mode == "threshold" and progress > 0:
            rules = rpe.perturb_rules(rules, progress, random.Random(7))
        elif lf_mode == "correlated":
            rules = perturb_rules_correlated(
                rules, progress, random.Random(7)
            )
        elif lf_mode == "weak":
            weak = {}
            for st, rule_list in rules.items():
                singles = [r for r in rule_list if len(r) == 1]
                weak[st] = singles or rule_list[:1]
            rules = weak
    finally:
        rpe.STATES = old
    return rules


def run_held(x, y, s, held, graph_mode, progress, lf_mode):
    def z(a):
        return (a - a.mean(axis=0)) / (a.std(axis=0) + 1e-9)
    cal_parts = [z(x[s == q]) for q in sorted(set(s.tolist())) if q != held]
    cal_x = np.vstack(cal_parts)
    cal_y = np.concatenate([y[s == q] for q in sorted(set(s.tolist())) if q != held])
    rules = rules_for(cal_x, cal_y, progress, lf_mode)
    held_x = z(x[s == held])
    held_y = y[s == held]
    old = rpe.STATES
    rpe.STATES = list(ACT)
    try:
        votes = torch.tensor(rpe.vote_matrix(held_x, rules), dtype=torch.long)
    finally:
        rpe.STATES = old
    mask = cycle_mask(graph_mode)
    full = build_transition_mask(len(ACT), [(i, j) for i in range(len(ACT))
                                            for j in range(len(ACT)) if i != j])
    kw = dict(accuracy_min=1 / len(ACT) + 0.05, stay_prob=0.8,
              residual_mode="renormalize", iterations=8, seed=0)
    paths = {"PWS": fit_and_decode(votes, full, method="b0", **kw)[0]}
    paths["Diag"], diag_model = fit_and_decode(votes, full, method="b1", **kw)
    paths["Hard"] = fit_and_decode(votes, mask, method="b1", **kw)[0]
    paths["Soft"] = fit_and_decode(votes, mask, method="b1",
                                   forbidden_prob=1e-3, **kw)[0]
    act_arr = np.array(ACT)
    acc = {k: round(float((act_arr[p.numpy()] == held_y).mean()), 5)
           for k, p in paths.items()}
    best_acc = max(acc.values())
    best = next(m for m, a in acc.items() if abs(a - best_acc) < 1e-9)
    feat = structural_features(
        paths["Diag"], votes, mask, reachability(mask),
        state_order=STATE_ORDER if graph_mode in ("dir", "missing") else None,
    )
    pick = select_algorithm(feat, "high",
                            mean_rule_accuracy=float(diag_model.labeler_probs()[1].mean()))
    return {
        "subject": int(held),
        "graph": graph_mode,
        "rule_noise": progress,
        "lf_mode": lf_mode,
        "n_windows": len(held_y),
        "n_rules": sum(len(v) for v in rules.values()),
        "mask_edges": int(mask.sum()),
        "mask_density": round(float(mask.sum()) / (len(ACT) ** 2), 4),
        "acc": acc,
        "best": best,
        "pick": pick,
        "correct": abs(acc[pick] - best_acc) < 1e-9,
        "regret_pp": round(100 * (best_acc - acc[pick]), 5),
        "features": feat.to_dict(),
    }




