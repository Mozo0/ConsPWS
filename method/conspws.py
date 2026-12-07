"""ConsPWS and its four transition variants."""
from __future__ import annotations

import numpy as np
import torch

from func.pws_model import build_transition_mask, fit_and_decode
from func.types import Unit
from method.base import BaseMethod


def full_support(n_states: int) -> torch.Tensor:
    return build_transition_mask(
        n_states, [(i, j) for i in range(n_states)
                   for j in range(n_states) if i != j])


class ConsPWS(BaseMethod):
    """Scalar-emission label model with a supplied transition support.

    variant: ``PWS`` (independent), ``Diag`` (dwell only), ``Hard``
    (support-constrained), ``Soft`` (support with leakage).
    """

    def __init__(self, variant: str = "Hard", stay_prob: float = 0.95,
                 iterations: int = 30, accuracy_min: float | None = None,
                 forbidden_prob: float = 1e-3, residual_mode: str = "spread",
                 seed: int = 0) -> None:
        if variant not in ("PWS", "Diag", "Hard", "Soft"):
            raise ValueError(f"unknown ConsPWS variant: {variant}")
        self.variant = variant
        self.stay_prob = stay_prob
        self.iterations = iterations
        self.accuracy_min = accuracy_min
        self.forbidden_prob = forbidden_prob
        self.residual_mode = residual_mode
        self.seed = seed
        self.name = f"ConsPWS-{variant}"

    def predict(self, unit: Unit) -> np.ndarray:
        votes = torch.as_tensor(unit.votes, dtype=torch.long)
        support = torch.as_tensor(unit.support, dtype=torch.bool)
        prior = torch.log(torch.as_tensor(unit.prior, dtype=torch.float64))
        accuracy_min = (self.accuracy_min if self.accuracy_min is not None
                        else 1.0 / unit.n_states + 0.05)

        if self.variant == "PWS":
            _, model = fit_and_decode(
                votes, support, method="b0", accuracy_min=accuracy_min,
                iterations=self.iterations, seed=self.seed)
            return model.decode_iid(
                model.sequence_emission(votes) + prior).numpy()

        if self.variant == "Diag":
            mask = full_support(unit.n_states)
            kwargs = {}
        else:
            mask = support
            kwargs = ({"forbidden_prob": self.forbidden_prob}
                      if self.variant == "Soft" else {})
        _, model = fit_and_decode(
            votes, mask, method="b1", accuracy_min=accuracy_min,
            iterations=self.iterations, seed=self.seed,
            stay_prob=self.stay_prob, residual_mode=self.residual_mode,
            **kwargs)
        return model.viterbi(model.sequence_emission(votes) + prior).numpy()
