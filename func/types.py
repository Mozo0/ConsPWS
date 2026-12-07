"""Shared data contracts between datasets, methods and pipelines."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Unit:
    """One evaluation unit: a sequence of weak votes with its support graph."""

    name: str
    votes: np.ndarray          # (T, M) int, -1 = abstain
    truth: np.ndarray          # (T,) int
    support: np.ndarray        # (L, L) bool, self-loops included
    n_states: int
    prior: np.ndarray          # (L,) class prior
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.votes = np.asarray(self.votes, dtype=np.int64)
        self.truth = np.asarray(self.truth, dtype=np.int64)
        self.support = np.asarray(self.support, dtype=bool)
        self.prior = np.asarray(self.prior, dtype=np.float64)
