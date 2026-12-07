"""Synthetic evaluation under the uniform protocol used for PAMAP2.

All frames are evaluated; zero-vote and ambiguous frames receive a
label-free prior derived from vote statistics before decoding.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


from func.synthetic_experiment import build_vote_matrix, perturb_edges
from func.pws_model import (build_transition_mask, fit_and_decode,
                             matched_stay_from_mask)
from func.synthetic_data import SyntheticDataset


def vote_prior(votes: np.ndarray, n_states: int) -> np.ndarray:
    """Label-free prior: empirical vote-state distribution over all votes."""
    flat = votes[votes >= 0]
    if len(flat) == 0:
        return np.full(n_states, 1.0 / n_states)
    counts = np.bincount(flat, minlength=n_states).astype(float)
    return counts / counts.sum()


def raw_majority(votes: np.ndarray, prior_idx: int, truth: list[str],
                 state_names: list[str]) -> float:
    preds = []
    for t in range(votes.shape[0]):
        row = votes[t][votes[t] >= 0]
        preds.append(state_names[int(np.bincount(row).argmax())]
                     if len(row) else state_names[prior_idx])
    return round(sum(1 for p, l in zip(preds, truth) if p == l) / len(truth), 4)


def eval_method(votes: np.ndarray, mask: torch.Tensor, method: str,
                prior: np.ndarray, truth: list[str], state_names: list[str],
                seed: int = 0, iterations: int = 30) -> float:
    vt = torch.tensor(votes, dtype=torch.long)
    kwargs = {"accuracy_min": 0.5, "iterations": iterations, "seed": seed}
    if method == "b2":
        kwargs.update({"stay_prob": 0.95, "forbidden_prob": 1e-3})
    elif method == "b1":
        kwargs.update({"stay_prob": 0.95})
    _, model = fit_and_decode(vt, mask, method="b1" if method in ("b1", "b2")
                              else "b0", **kwargs)
    em = model.sequence_emission(vt) + torch.log(
        torch.tensor(prior, dtype=torch.float64))
    if method == "b0":
        decoded = em.argmax(dim=1)
    else:
        decoded = model.viterbi(em)
    preds = [state_names[int(x)] for x in decoded.tolist()]
    return round(sum(1 for p, l in zip(preds, truth) if p == l) / len(truth), 4)


def acc_on_covered(preds_all: list[str], truth: list[str],
                   covered: np.ndarray) -> float:
    n = int(covered.sum())
    if n == 0:
        return 0.0
    return round(sum(1 for p, l, c in zip(preds_all, truth, covered)
                     if c and p == l) / n, 4)


def run_dataset(ds: SyntheticDataset, edges: list[tuple[str, str]] | None,
                seed: int = 0, iterations: int = 30) -> dict:
    votes, state_names = build_vote_matrix(ds, 200)
    truth = [row["expected_state"] for row in ds.frames]
    L = len(state_names)
    prior = vote_prior(votes, L)
    prior_idx = int(prior.argmax())
    if edges is None:
        edges = ds.edges
    label_index = {s: i for i, s in enumerate(state_names)}
    edges_idx = [(label_index[a], label_index[b]) for a, b in edges]
    edges_idx += [(b, a) for a, b in edges_idx]
    mask = build_transition_mask(L, edges_idx)
    votes_np = votes.numpy()
    covered = (votes_np >= 0).any(axis=1)

    def decode(method: str) -> tuple[list[str], list[str]]:
        vt = torch.tensor(votes, dtype=torch.long)
        kwargs = {"accuracy_min": 0.5, "iterations": iterations, "seed": seed}
        if method == "b2":
            kwargs.update({"stay_prob": 0.95, "forbidden_prob": 1e-3})
        elif method == "b1":
            kwargs.update({"stay_prob": 0.95})
        _, model = fit_and_decode(
            vt, mask, method="b1" if method in ("b1", "b2") else "b0",
            **kwargs)
        em = model.sequence_emission(vt)
        prior_logp = torch.log(torch.tensor(prior, dtype=torch.float64))
        if method == "b0":
            decoded_covered = em.argmax(dim=1)
            decoded_all = (em + prior_logp).argmax(dim=1)
        else:
            decoded_covered = model.viterbi(em)
            decoded_all = model.viterbi(em + prior_logp)
        return (
            [state_names[int(x)] for x in decoded_all.tolist()],
            [state_names[int(x)] for x in decoded_covered.tolist()],
        )

    def raw_preds() -> list[str]:
        preds = []
        for t in range(votes_np.shape[0]):
            row = votes_np[t][votes_np[t] >= 0]
            preds.append(state_names[int(np.bincount(row).argmax())]
                         if len(row) else state_names[prior_idx])
        return preds

    a_preds, a_cov_preds = decode("b0")
    b1_preds, b1_cov_preds = decode("b1")
    b2_preds, b2_cov_preds = decode("b2")

    def decode_renorm(matched: bool) -> list[str]:
        vt = torch.tensor(votes, dtype=torch.long)
        kwargs = {"accuracy_min": 0.5, "iterations": iterations, "seed": seed,
                  "stay_prob": 0.95, "residual_mode": "renormalize"}
        use_mask = mask
        if matched:
            use_mask = full_mask
            kwargs = {"accuracy_min": 0.5, "iterations": iterations, "seed": seed,
                      "stay_prob": 0.95, "residual_mode": "spread",
                      "stay_per_state": matched_stay_from_mask(mask, 0.95)}
        _, model = fit_and_decode(vt, use_mask, method="b1", **kwargs)
        em = model.sequence_emission(vt)
        prior_logp = torch.log(torch.tensor(prior, dtype=torch.float64))
        return [state_names[int(x)] for x in model.viterbi(em + prior_logp).tolist()]

    full_mask = torch.ones(L, L, dtype=torch.bool)
    renorm_preds = decode_renorm(False)
    try:
        matched_preds = decode_renorm(True)
    except ValueError:
        matched_preds = None
    _, full_model = fit_and_decode(torch.tensor(votes, dtype=torch.long), full_mask,
                                   method="b1", accuracy_min=0.5,
                                   iterations=iterations, seed=seed, stay_prob=0.95)
    full_em = full_model.sequence_emission(torch.tensor(votes, dtype=torch.long))
    full_prior_logp = torch.log(torch.tensor(prior, dtype=torch.float64))
    b1_full_preds = [state_names[int(x)] for x in
                     full_model.viterbi(full_em + full_prior_logp).tolist()]
    rawp = raw_preds()
    accuracy = lambda preds: round(
        sum(1 for p, label in zip(preds, truth) if p == label) / len(truth), 4
    )
    matched_acc = accuracy(matched_preds) if matched_preds is not None else None
    return {
        "raw": raw_majority(votes, prior_idx, truth, state_names),
        "A": accuracy(a_preds),
        "B1": accuracy(b1_preds),
        "B2": accuracy(b2_preds),
        "coverage": round(float(covered.mean()), 4),
        "raw_cov": acc_on_covered(rawp, truth, covered),
        "A_cov": acc_on_covered(a_cov_preds, truth, covered),
        "B1_cov": acc_on_covered(b1_cov_preds, truth, covered),
        "B2_cov": acc_on_covered(b2_cov_preds, truth, covered),
        "B1_renorm": accuracy(renorm_preds),
        "B1_matched": matched_acc,
        "B1_full": accuracy(b1_full_preds),
    }




