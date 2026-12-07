"""Structural-choice accuracy and regret (SC table)."""
from __future__ import annotations

import argparse

import numpy as np

from dataset.pamap2 import Pamap2Dataset
from dataset.synthetic import SyntheticDataset
from dataset.uci_har import UciHarDataset
from func.metrics import accuracy
from method.conspws import ConsPWS
from method.selector import StructuralChoice
from pipeline.base import BasePipeline


class SelectionPipeline(BasePipeline):
    name = "selection"

    def __init__(self, datasets=("synthetic", "pamap2", "uci"),
                 synthetic_seed: int = 0, pamap2_subject: str = "subject101",
                 uci_subject: int = 1, iterations: int = 10,
                 stay_prob: float = 0.95, out_dir: str = "result") -> None:
        super().__init__(out_dir)
        self.datasets = tuple(datasets)
        self.synthetic_seed = synthetic_seed
        self.pamap2_subject = pamap2_subject
        self.uci_subject = uci_subject
        self.iterations = iterations
        self.stay_prob = stay_prob

    def _selection(self, units, accuracy_min=None, stay_prob: float = 0.95,
                   residual_mode: str = "spread") -> dict:
        variants = {
            name: ConsPWS(name, iterations=self.iterations,
                          stay_prob=stay_prob, accuracy_min=accuracy_min,
                          residual_mode=residual_mode)
            for name in ("PWS", "Diag", "Hard", "Soft")
        }
        selector = StructuralChoice(
            iterations=self.iterations, stay_prob=stay_prob,
            accuracy_min=accuracy_min, residual_mode=residual_mode)
        hits, regrets, picks = 0, [], {}
        for unit in units:
            acc = {name: accuracy(method.predict(unit), unit.truth)
                   for name, method in variants.items()}
            best = max(acc.values())
            pick = selector.choose(unit)
            hits += int(acc[pick] == best)
            regrets.append(100 * (best - acc[pick]))
            picks[pick] = picks.get(pick, 0) + 1
        return {"n": len(units), "optimal_hits": hits,
                "mean_regret_pp": round(float(np.mean(regrets)), 3),
                "picks": picks}

    def run(self) -> dict:
        payload = {}
        if "synthetic" in self.datasets:
            units = list(SyntheticDataset(
                seeds=(self.synthetic_seed,)).units())
            payload["Synthetic"] = self._selection(
                units, 0.5, 0.85, "spread")
        if "pamap2" in self.datasets:
            units = list(Pamap2Dataset(
                subjects=(self.pamap2_subject,)).units())
            payload["PAMAP2"] = self._selection(
                units, 1 / 12 + 0.05, 0.8, "renormalize")
        if "uci" in self.datasets:
            units = list(UciHarDataset(
                subjects=(self.uci_subject,)).units())
            payload["UCI HAR"] = self._selection(
                units, 1 / 6 + 0.05, 0.8, "renormalize")
        self.save(payload, "selection.json")
        print(payload)
        return payload


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="synthetic,pamap2,uci")
    ap.add_argument("--synthetic_seed", type=int, default=0)
    ap.add_argument("--pamap2_subject", default="subject101")
    ap.add_argument("--uci_subject", type=int, default=1)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--out_dir", default="result")
    args = ap.parse_args()
    SelectionPipeline(
        datasets=args.datasets.split(","),
        synthetic_seed=args.synthetic_seed,
        pamap2_subject=args.pamap2_subject,
        uci_subject=args.uci_subject,
        iterations=args.iterations, out_dir=args.out_dir).run()


if __name__ == "__main__":
    _main()
