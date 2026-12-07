"""Reproduced weak-supervision baselines."""
from __future__ import annotations

import numpy as np
import torch

from func.pws_model import build_transition_mask, fit_and_decode
from func.sota_baselines import WeakHMM, derive_link_votes
from func.types import Unit
from method.base import BaseMethod


class PWS(BaseMethod):
    """Independent label model with one accuracy per LF."""

    name = "PWS"

    def __init__(self, iterations: int = 15) -> None:
        self.iterations = iterations

    def predict(self, unit: Unit) -> np.ndarray:
        votes = torch.as_tensor(unit.votes, dtype=torch.long)
        support = torch.as_tensor(unit.support, dtype=torch.bool)
        prior = torch.log(torch.as_tensor(unit.prior, dtype=torch.float64))
        _, model = fit_and_decode(
            votes, support, method="b0",
            accuracy_min=1.0 / unit.n_states + 0.05,
            iterations=self.iterations, seed=0)
        return model.decode_iid(
            model.sequence_emission(votes) + prior).numpy()


class _WeakHMMMethod(BaseMethod):
    def __init__(self, emission: str, linking: bool = False,
                 link_mode: str = "both", iterations: int = 15) -> None:
        self.emission = emission
        self.linking = linking
        self.link_mode = link_mode
        self.iterations = iterations

    def predict(self, unit: Unit) -> np.ndarray:
        votes = torch.as_tensor(unit.votes, dtype=torch.long)
        prior = torch.log(torch.as_tensor(unit.prior, dtype=torch.float64))
        model = WeakHMM(
            unit.n_states, unit.votes.shape[1], emission=self.emission,
            linking=self.linking, link_mode=self.link_mode)
        model.fit(votes, iterations=self.iterations)
        c = d = None
        if self.linking:
            c, d = model.link_terms(derive_link_votes(votes))
        return model.viterbi(
            model.sequence_emission(votes) + prior, c, d).numpy()


class LearnedHMM(_WeakHMMMethod):
    name = "Learned HMM"

    def __init__(self, iterations: int = 15) -> None:
        super().__init__("scalar", linking=False, iterations=iterations)


class LinkedHMM(_WeakHMMMethod):
    name = "Linked HMM"

    def __init__(self, iterations: int = 15) -> None:
        super().__init__("scalar", linking=True, link_mode="same",
                         iterations=iterations)


class DawidSkene(BaseMethod):
    """Classic per-LF confusion-matrix annotator model."""

    name = "Dawid-Skene"

    def __init__(self, iterations: int = 15) -> None:
        self.iterations = iterations

    def predict(self, unit: Unit) -> np.ndarray:
        votes = torch.as_tensor(unit.votes, dtype=torch.long)
        prior = torch.log(torch.as_tensor(unit.prior, dtype=torch.float64))
        mask = build_transition_mask(
            unit.n_states, [(i, j) for i in range(unit.n_states)
                            for j in range(unit.n_states) if i != j])
        _, model = fit_and_decode(
            votes, mask, method="b0", emission="confusion",
            accuracy_min=1.0 / unit.n_states + 0.05,
            iterations=self.iterations, seed=0)
        return model.decode_iid(
            model.sequence_emission(votes) + prior).numpy()


class FlyingSquid(BaseMethod):
    """Agreement-moment weighted vote."""

    name = "FlyingSquid"

    def predict(self, unit: Unit) -> np.ndarray:
        votes = np.asarray(unit.votes, dtype=int)
        n_states = unit.n_states
        _, n_lfs = votes.shape
        active = votes >= 0
        agree = np.full((n_lfs, n_lfs), 0.5, dtype=float)
        for j in range(n_lfs):
            for k in range(n_lfs):
                both = active[:, j] & active[:, k]
                if j == k:
                    agree[j, k] = 1.0
                elif both.sum() > 0:
                    agree[j, k] = float((votes[both, j] == votes[both, k]).mean())
        sym = 0.5 * (agree + agree.T)
        centered = sym - sym.mean(axis=0, keepdims=True)
        vals, vecs = np.linalg.eigh(centered)
        strength = np.abs(vecs[:, np.argmax(vals)])
        strength = (strength / strength.sum() if strength.sum() > 1e-12
                    else np.ones(n_lfs) / n_lfs)
        states = np.arange(n_states)
        onehot = (votes[:, :, None] == states[None, None, :]) * active[:, :, None]
        weighted = (onehot * strength[None, :, None]).sum(axis=1)
        denom = (active * strength[None, :]).sum(axis=1, keepdims=True)
        scores = weighted / np.clip(denom, 1e-12, None)
        scores = 0.98 * scores + 0.02 / n_states
        logits = np.log(np.clip(scores, 1e-12, None)) + np.log(
            np.clip(unit.prior, 1e-12, None))[None, :]
        return logits.argmax(axis=1)
