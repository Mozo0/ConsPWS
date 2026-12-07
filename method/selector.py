"""Label-free structural choice (SC)."""
from __future__ import annotations

import numpy as np
import torch

from func.pws_model import fit_and_decode
from func.selector import reachability, select_algorithm, structural_features
from func.types import Unit
from method.base import BaseMethod
from method.conspws import ConsPWS, full_support


class StructuralChoice(BaseMethod):
    """Choose among PWS / Diag / Hard / Soft from unlabeled evidence."""

    name = "ConsPWS+SC"

    def __init__(self, confidence: str = "medium", stay_prob: float = 0.95,
                 iterations: int = 30, accuracy_min: float | None = None,
                 residual_mode: str = "spread", seed: int = 0) -> None:
        self.confidence = confidence
        self.stay_prob = stay_prob
        self.iterations = iterations
        self.accuracy_min = accuracy_min
        self.residual_mode = residual_mode
        self.seed = seed

    def choose(self, unit: Unit) -> str:
        votes = torch.as_tensor(unit.votes, dtype=torch.long)
        support = torch.as_tensor(unit.support, dtype=torch.bool)
        prior = torch.log(torch.as_tensor(unit.prior, dtype=torch.float64))
        mask = full_support(unit.n_states)
        _, model = fit_and_decode(
            votes, mask, method="b1", accuracy_min=self.accuracy_min or 0.5,
            iterations=self.iterations, seed=self.seed,
            stay_prob=self.stay_prob, residual_mode=self.residual_mode)
        path = model.viterbi(model.sequence_emission(votes) + prior)
        features = structural_features(
            path, votes, support, reachability(support))
        return select_algorithm(features, self.confidence)

    def predict(self, unit: Unit) -> np.ndarray:
        variant = self.choose(unit)
        return ConsPWS(
            variant, stay_prob=self.stay_prob, iterations=self.iterations,
            accuracy_min=self.accuracy_min, residual_mode=self.residual_mode,
            seed=self.seed).predict(unit)
