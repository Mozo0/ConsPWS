"""PAMAP2 quick verification (plan_02 Step C for candidate 2).

Subject-level split: calibration subjects 101-105 (rule thresholds,
transition mask, and class prior), evaluation subjects 106-108. Calibration
labels construct these reproducible proxies for expert knowledge; evaluation
labels are used only to report held-out-subject accuracy. Rules are
threshold-based on IMU window features, and the mask comes from the calibration
empirical transition matrix (>=2 occurrences, self-loops kept).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


from func.pamap2 import ACTIVITY_NAMES, load_subject, window_features
from func.pws_model import build_transition_mask, fit_and_decode

STATES = sorted(ACTIVITY_NAMES.keys())
STATE_NAMES = [ACTIVITY_NAMES[s] for s in STATES]
DEFAULT_CAL_SUBJECTS = ["subject101", "subject102", "subject103", "subject104",
                        "subject105"]
DEFAULT_EVAL_SUBJECTS = ["subject106", "subject107", "subject108"]


def load_subjects(data_dir: Path, names: list[str],
                  win: int, step: int) -> dict[str, tuple[np.ndarray, list[int], list[str]]]:
    out = {}
    for name in names:
        df = load_subject(data_dir / f"{name}.dat")
        feats, labels, feat_names = window_features(df, win=win, step=step)
        if len(labels) >= 100:
            out[name] = (feats, labels, feat_names)
    return out


def rank_features(feats: np.ndarray, labels: list[int]) -> dict[int, list[str]]:
    """Rank features per state by median-gap / pooled-IQR separation."""
    names = None
    n = feats.shape[1]
    ranking: dict[int, list[str]] = {}
    for st in STATES:
        sel = np.array([l == st for l in labels])
        others = ~sel
        if sel.sum() < 10 or others.sum() < 10:
            ranking[st] = []
            continue
        scores = []
        for j in range(n):
            v = feats[:, j]
            med1, med2 = np.median(v[sel]), np.median(v[others])
            iqr = np.percentile(v, 75) - np.percentile(v, 25) + 1e-9
            scores.append(abs(med1 - med2) / iqr)
        order = np.argsort(scores)[::-1]
        ranking[st] = [f"f{j}" for j in order[:6]]
    return ranking


def zscore_by_subject(subjects: dict[str, tuple[np.ndarray, list[int], list[str]]]
                      ) -> dict[str, tuple[np.ndarray, list[int], list[str]]]:
    """Per-subject feature normalization (unsupervised, no labels used)."""
    out = {}
    for name, (feats, labels, fnames) in subjects.items():
        mu = feats.mean(axis=0)
        sd = feats.std(axis=0) + 1e-9
        out[name] = ((feats - mu) / sd, labels, fnames)
    return out


def candidate_bands(feats: np.ndarray, labels: list[int]) -> dict[int, list[tuple[int, float, float]]]:
    """Per-state condition candidates: percentile bands over the full feature
    ranking (including weak features for wrong-attribute rule injection)."""
    ranking = rank_features(feats, labels)
    conds: dict[int, list[tuple[int, float, float]]] = {}
    for st in STATES:
        sel = np.array([l == st for l in labels])
        if sel.sum() < 20:
            continue
        st_vals = feats[sel]
        top = [int(k[1:]) for k in ranking.get(st, [])[:16]]
        bands = [(5, 95), (15, 85), (25, 75)]
        for j in top:
            vals = st_vals[:, j]
            for lo_p, hi_p in bands:
                lo = float(np.percentile(vals, lo_p))
                hi = float(np.percentile(vals, hi_p))
                if hi - lo > 1e-6:
                    conds.setdefault(st, []).append((j, lo, hi))
    return conds


def search_rules(feats: np.ndarray, labels: list[int], rng: random.Random,
                 min_precision: float = 0.4,
                 ) -> dict[int, list[list[tuple[int, float, float]]]]:
    """Reliability-tiered rule search (mimics the synthetic noisy-rule design):
      tier A (precision): 2-condition AND rules, precision >= 0.7;
      tier B (mid):       1-condition rules, precision 0.55-0.7;
      tier C (weak):      1-condition rules from weak features, precision
                          0.40-0.55 (wrong-attribute injection -> divergence).
    """
    conds = candidate_bands(feats, labels)
    rules: dict[int, list[list[tuple[int, float, float]]]] = {}
    sel_all = {st: np.array([l == st for l in labels]) for st in STATES}
    for st in STATES:
        pool = conds.get(st, [])
        if not pool:
            continue
        sel = sel_all[st]
        scored = []
        candidates = [(c,) for c in pool]
        for j in range(len(pool)):
            for k in range(j + 1, len(pool)):
                candidates.append((pool[j], pool[k]))
        rng.shuffle(candidates)
        for combo in candidates[:600]:
            fired = np.ones(feats.shape[0], dtype=bool)
            for j, lo, hi in combo:
                fired &= (feats[:, j] >= lo) & (feats[:, j] <= hi)
            n_fire = int(fired.sum())
            if n_fire < 5:
                continue
            n_tp = int((fired & sel).sum())
            prec = n_tp / n_fire
            rec = n_tp / max(1, int(sel.sum()))
            if prec >= min_precision and rec >= 0.05:
                scored.append((prec * rec, prec, rec, list(combo)))
        chosen: list[list[tuple[int, float, float]]] = []
        hi = [s for s in scored if len(s[3]) >= 2 and s[1] >= 0.7]
        hi.sort(key=lambda x: -x[0])
        chosen.extend(c[3] for c in hi[:2])
        mid = [s for s in scored if len(s[3]) == 1 and 0.55 <= s[1] < 0.7]
        mid.sort(key=lambda x: -x[0])
        if mid:
            chosen.append(mid[0][3])
        weak = [s for s in scored if len(s[3]) == 1 and 0.40 <= s[1] < 0.55]
        weak.sort(key=lambda x: -x[1])
        chosen.extend(c[3] for c in weak[:2])
        rules[st] = chosen
    return rules


def perturb_rules(rules: dict, scale: float, rng: random.Random) -> dict:
    """Threshold noise (thr scenario): multiply each bound by 1 +/- scale."""
    out = {}
    for st, rule_list in rules.items():
        out[st] = []
        for conds in rule_list:
            new_conds = []
            for j, lo, hi in conds:
                f1 = 1.0 + rng.uniform(-scale, scale)
                f2 = 1.0 + rng.uniform(-scale, scale)
                new_conds.append((j, lo * f1, hi * f2))
            out[st].append(new_conds)
    return out


def vote_matrix(feats: np.ndarray, rules: dict) -> np.ndarray:
    votes = np.full((feats.shape[0], 0), -1, dtype=int)
    for st, rule_list in rules.items():
        st_idx = STATES.index(st)
        for conds in rule_list:
            fired = np.ones(feats.shape[0], dtype=bool)
            for j, lo, hi in conds:
                fired &= (feats[:, j] >= lo) & (feats[:, j] <= hi)
            v = np.full(feats.shape[0], -1, dtype=int)
            v[fired] = st_idx
            votes = np.hstack([votes, v.reshape(-1, 1)])
    return votes


def majority_vote(votes: np.ndarray) -> list[int]:
    preds = []
    for t in range(votes.shape[0]):
        row = votes[t][votes[t] >= 0]
        if len(row) == 0:
            preds.append(-1)
        else:
            counts = np.bincount(row)
            preds.append(int(np.argmax(counts)))
    return preds


def exact_acc(preds: list[int], labels: list[int]) -> float:
    n = len(labels)
    return sum(1 for p, l in zip(preds, labels)
               if p >= 0 and p < len(STATES) and STATES[p] == l) / n


def with_prior_fallback(preds: list[int], prior: int) -> list[int]:
    """Replace -1 (no rule fired) with the calibration majority class."""
    return [p if p >= 0 else prior for p in preds]


def calibration_mask(
    label_sequences: list[list[int]], min_count: int = 2
) -> torch.Tensor:
    """Directed mask pooled across calibration sequences without boundary edges."""
    idx = {s: i for i, s in enumerate(STATES)}
    mat = np.zeros((len(STATES), len(STATES)), dtype=int)
    for labels in label_sequences:
        for a, b in zip(labels[:-1], labels[1:]):
            mat[idx[a], idx[b]] += 1
    edges = [(i, j) for i in range(len(STATES)) for j in range(len(STATES))
             if i != j and mat[i, j] >= min_count]
    return build_transition_mask(len(STATES), edges, self_loops=True)


def run(data_dir: Path, win: int, out_path: Path, seed: int = 0,
        step: int = 500, thr_scale: float = 0.0,
        graph_frac: float = 0.0,
        cal_subjects: list[str] | None = None,
        eval_subjects: list[str] | None = None) -> None:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    cal_names = cal_subjects or DEFAULT_CAL_SUBJECTS
    evl_names = eval_subjects or DEFAULT_EVAL_SUBJECTS
    cal = zscore_by_subject(load_subjects(data_dir, cal_names, win, step))
    evl = zscore_by_subject(load_subjects(data_dir, evl_names, win, step))
    if not cal or not evl:
        print(f"missing data: cal={len(cal)} eval={len(evl)}")
        return
    cal_feats = np.vstack([cal[s][0] for s in cal])
    cal_labels = [l for s in cal for l in cal[s][1]]

    rules = search_rules(cal_feats, cal_labels, rng)
    if thr_scale > 0.0:
        rules = perturb_rules(rules, thr_scale, rng)
    mask = calibration_mask([cal[s][1] for s in cal])
    if graph_frac > 0.0:
        edges = [(i, j) for i in range(len(STATES)) for j in range(len(STATES))
                 if i != j and mask[i, j].item()]
        rng.shuffle(edges)
        n_del = int(round(graph_frac * len(edges)))
        mask = build_transition_mask(len(STATES), edges[n_del:],
                                     self_loops=True)
    full_mask = build_transition_mask(
        len(STATES),
        [(i, j) for i in range(len(STATES)) for j in range(len(STATES))
         if i != j],
        self_loops=True,
    )
    from collections import Counter
    prior_label = Counter(cal_labels).most_common(1)[0][0]
    prior_idx = STATES.index(prior_label)
    prior_probs = np.array(
        [cal_labels.count(STATES[i]) / len(cal_labels)
         for i in range(len(STATES))], dtype=float)
    print("mask edges (non-self):",
          sum(1 for i in range(len(STATES)) for j in range(len(STATES))
              if i != j and mask[i, j].item()))
    n_rules = sum(len(v) for v in rules.values())
    print(f"rules per state: {[len(rules.get(s, [])) for s in STATES]}")

    cal_votes = vote_matrix(cal_feats, rules)
    cal_raw = exact_acc(with_prior_fallback(majority_vote(cal_votes), prior_idx),
                        cal_labels)
    print(f"calibration raw majority acc = {cal_raw:.3f} (target 0.5-0.85)")

    results = {"config": {"win": win, "step": step, "thr_scale": thr_scale,
                          "graph_frac": graph_frac,
                          "cal": cal_names, "eval": evl_names,
                          "seed": seed},
               "records": []}
    pooled = {"raw": [], "A": [], "B1": [], "B2": [], "B1_full": []}
    for subj in evl_names:
        if subj not in evl:
            continue
        feats, labels, _ = evl[subj]
        votes = vote_matrix(feats, rules)
        raw_acc = exact_acc(with_prior_fallback(majority_vote(votes), prior_idx),
                            labels)
        votes_t = torch.tensor(votes, dtype=torch.long)
        row = {"subject": subj, "n_windows": len(labels), "raw": round(raw_acc, 4)}
        prior_logp = torch.log(torch.tensor(prior_probs, dtype=torch.float64))
        for name, method, kwargs in [
            ("A", "b0", {"accuracy_min": 1.0 / len(STATES) + 0.05}),
            ("B1", "b1", {"accuracy_min": 1.0 / len(STATES) + 0.05,
                          "stay_prob": 0.8}),
            ("B2", "b1", {"accuracy_min": 1.0 / len(STATES) + 0.05,
                          "stay_prob": 0.8, "forbidden_prob": 1e-3}),
        ]:
            _, model = fit_and_decode(votes_t, mask, method=method,
                                      iterations=8, seed=seed, **kwargs)
            em = model.sequence_emission(votes_t) + prior_logp
            if method == "b0":
                decoded = em.argmax(dim=1)
            else:
                decoded = model.viterbi(em)
            acc = exact_acc([int(x) for x in decoded.tolist()], labels)
            row[name] = round(acc, 4)
            pooled[name].append(acc)
        _, model = fit_and_decode(
            votes_t, full_mask, method="b1",
            accuracy_min=1.0 / len(STATES) + 0.05, stay_prob=0.8,
            iterations=8, seed=seed)
        em = model.sequence_emission(votes_t) + prior_logp
        row["B1_full"] = round(
            exact_acc([int(x) for x in model.viterbi(em).tolist()], labels), 4)
        pooled["B1_full"].append(row["B1_full"])
        pooled["raw"].append(raw_acc)
        results["records"].append(row)
        print(row)

    results["pooled"] = {k: round(float(np.mean(v)), 4)
                         for k, v in pooled.items() if v}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print("pooled:", results["pooled"])
    print(f"saved -> {out_path}")




