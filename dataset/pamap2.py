"""PAMAP2 leave-one-subject-out dataset."""
from __future__ import annotations

import random
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from dataset.base import BaseDataset
from func.pamap2_experiment import STATES, search_rules, vote_matrix
from func.pamap2_loo import SUBJECTS, load_features, zscore
from func.pamap2_protocol import perturb, protocol_mask
from func.types import Unit


class Pamap2Dataset(BaseDataset):
    """PAMAP2 protocol with held-out subjects."""

    name = "pamap2"

    def __init__(self, condition: str = "protocol",
                 data_dir: str | Path = "data/pamap2/PAMAP2_Dataset/Protocol",
                 win: int = 1000, step: int = 500,
                 subjects: Iterable[str] | None = None,
                 seed: int = 0) -> None:
        self.condition = condition
        self.data_dir = Path(data_dir)
        self.win = win
        self.step = step
        self.subjects = tuple(subjects) if subjects else SUBJECTS
        self.seed = seed

    def units(self) -> Iterable[Unit]:
        raw = {}
        for name in SUBJECTS:
            feats, labels = load_features(
                self.data_dir, name, self.win, self.step)
            if len(labels) >= 100:
                raw[name] = (zscore(feats), labels)
        if not raw:
            return

        mask = protocol_mask()
        if self.condition == "delete30":
            mask = perturb(mask, "delete", 0.3, seed=self.seed)
        elif self.condition == "add30":
            mask = perturb(mask, "add", 0.3, seed=self.seed)
        n_states = len(STATES)

        held_list = [s for s in self.subjects if s in raw]
        for held in held_list:
            cal_names = [n for n in raw if n != held]
            cal_feats = np.vstack([raw[n][0] for n in cal_names])
            cal_labels = [label for n in cal_names for label in raw[n][1]]
            rng = random.Random(self.seed * 100 + int(held[-3:]))
            rules = search_rules(cal_feats, cal_labels, rng)
            feats, labels = raw[held]
            votes = vote_matrix(feats, rules)
            truth = np.asarray([STATES.index(label) for label in labels])
            prior = np.asarray(
                [cal_labels.count(state) / len(cal_labels)
                 for state in STATES], dtype=np.float64)
            yield Unit(
                name=f"{self.condition}_{held}",
                votes=votes,
                truth=truth,
                support=mask.numpy(),
                n_states=n_states,
                prior=prior,
                meta={"subject": held, "condition": self.condition},
            )
