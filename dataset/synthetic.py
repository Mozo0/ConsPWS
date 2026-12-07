"""Synthetic sequence datasets."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from dataset.base import BaseDataset
from func.pws_model import build_transition_mask
from func.synthetic_data import SyntheticDataset as SyntheticData
from func.synthetic_experiment import build_vote_matrix
from func.synthetic_protocol import vote_prior
from func.types import Unit


class SyntheticDataset(BaseDataset):
    """Six-state synthetic tiers (clean / syn / heavy)."""

    name = "synthetic"

    def __init__(self, root: str | Path = "data/synthetic",
                 tiers: Iterable[str] = ("clean", "syn", "heavy"),
                 seeds: Iterable[int] = range(10),
                 window: int = 200) -> None:
        self.root = Path(root)
        self.tiers = tuple(tiers)
        self.seeds = tuple(seeds)
        self.window = window

    def units(self) -> Iterable[Unit]:
        for tier in self.tiers:
            for seed in self.seeds:
                path = self.root / f"{tier}_seed{seed}"
                if not path.exists():
                    continue
                data = SyntheticData.load(path)
                votes, names = build_vote_matrix(data, self.window)
                index = {name: i for i, name in enumerate(names)}
                truth = np.asarray(
                    [index[row["expected_state"]] for row in data.frames])
                edges = []
                for a, b in data.edges:
                    edges += [(index[a], index[b]), (index[b], index[a])]
                support = build_transition_mask(
                    len(names), edges).numpy()
                votes_np = votes.numpy()
                yield Unit(
                    name=f"{tier}_seed{seed}",
                    votes=votes_np,
                    truth=truth,
                    support=support,
                    n_states=len(names),
                    prior=vote_prior(votes_np, len(names)),
                    meta={"tier": tier, "seed": seed},
                )
