"""Five-baseline SOTA comparison (Table 1)."""
from __future__ import annotations

import argparse

from dataset.pamap2 import Pamap2Dataset
from dataset.synthetic import SyntheticDataset
from dataset.uci_har import UciHarDataset
from func.metrics import accuracy
from method.baselines import (DawidSkene, FlyingSquid, LearnedHMM,
                              LinkedHMM, PWS)
from method.selector import StructuralChoice
from pipeline.base import BasePipeline
from pipeline.common import evaluate


class SotaPipeline(BasePipeline):
    name = "sota"

    def __init__(self, synthetic_seed: int = 0,
                 pamap2_subject: str = "subject101",
                 uci_subject: int = 1, iterations: int = 10,
                 out_dir: str = "result") -> None:
        super().__init__(out_dir)
        self.synthetic_seed = synthetic_seed
        self.pamap2_subject = pamap2_subject
        self.uci_subject = uci_subject
        self.iterations = iterations

    def _methods(self, accuracy_min=None, stay_prob: float = 0.95,
                 residual_mode: str = "spread") -> dict:
        return {
            "PWS": PWS(iterations=self.iterations),
            "Learned HMM": LearnedHMM(iterations=self.iterations),
            "Linked HMM": LinkedHMM(iterations=self.iterations),
            "Dawid-Skene": DawidSkene(iterations=self.iterations),
            "FlyingSquid": FlyingSquid(),
            "ConsPWS+SC": StructuralChoice(
                iterations=self.iterations, accuracy_min=accuracy_min,
                stay_prob=stay_prob, residual_mode=residual_mode),
        }

    def _summarize(self, units, methods) -> dict:
        return {
            name: round(100 * sum(evaluate(method, units).values())
                        / len(units), 2)
            for name, method in methods.items()
        }

    def run(self) -> dict:
        payload = {}
        synthetic = list(SyntheticDataset(
            seeds=(self.synthetic_seed,)).units())
        for tier in ("clean", "syn", "heavy"):
            units = [u for u in synthetic if u.meta.get("tier") == tier]
            if units:
                payload[f"Synthetic {tier}"] = self._summarize(
                    units, self._methods(0.5, 0.85, "spread"))
        pamap2 = list(Pamap2Dataset(
            subjects=(self.pamap2_subject,)).units())
        payload["PAMAP2"] = self._summarize(
            pamap2, self._methods(1 / 12 + 0.05, 0.8, "renormalize"))
        uci = list(UciHarDataset(
            subjects=(self.uci_subject,)).units())
        payload["UCI HAR"] = self._summarize(
            uci, self._methods(1 / 6 + 0.05, 0.8, "renormalize"))
        self.save(payload, "sota.json")
        print(payload)
        return payload


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic_seed", type=int, default=0)
    ap.add_argument("--pamap2_subject", default="subject101")
    ap.add_argument("--uci_subject", type=int, default=1)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--out_dir", default="result")
    args = ap.parse_args()
    SotaPipeline(
        synthetic_seed=args.synthetic_seed,
        pamap2_subject=args.pamap2_subject,
        uci_subject=args.uci_subject,
        iterations=args.iterations, out_dir=args.out_dir).run()


if __name__ == "__main__":
    _main()
