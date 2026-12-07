"""Public activity-recognition pipeline (PAMAP2 / UCI HAR, Table 4)."""
from __future__ import annotations

import argparse

from dataset.pamap2 import Pamap2Dataset
from dataset.uci_har import UciHarDataset
from method.conspws import ConsPWS
from method.selector import StructuralChoice
from pipeline.base import BasePipeline
from pipeline.common import evaluate


class ActivityPipeline(BasePipeline):
    name = "activity"

    def __init__(self, datasets=("pamap2", "uci"), subjects=None,
                 iterations: int = 8, stay_prob: float = 0.8,
                 residual_mode: str = "renormalize",
                 out_dir: str = "result") -> None:
        super().__init__(out_dir)
        self.datasets = tuple(datasets)
        self.subjects = subjects
        self.iterations = iterations
        self.stay_prob = stay_prob
        self.residual_mode = residual_mode

    def _methods(self) -> dict:
        return {
            "PWS": ConsPWS("PWS", iterations=self.iterations),
            "Diag": ConsPWS("Diag", iterations=self.iterations,
                            stay_prob=self.stay_prob,
                            residual_mode=self.residual_mode),
            "Hard": ConsPWS("Hard", iterations=self.iterations,
                            stay_prob=self.stay_prob,
                            residual_mode=self.residual_mode),
            "Soft": ConsPWS("Soft", iterations=self.iterations,
                            stay_prob=self.stay_prob,
                            residual_mode=self.residual_mode),
            "SC": StructuralChoice(iterations=self.iterations,
                                   stay_prob=self.stay_prob,
                                   residual_mode=self.residual_mode),
        }

    def run(self) -> dict:
        payload = {}
        if "pamap2" in self.datasets:
            subjects = ([self.subjects] if isinstance(self.subjects, str)
                        else self.subjects)
            dataset = Pamap2Dataset(subjects=subjects)
            units = list(dataset.units())
            payload["PAMAP2"] = {
                name: round(100 * sum(evaluate(method, units).values())
                            / len(units), 2)
                for name, method in self._methods().items()
            }
        if "uci" in self.datasets:
            subjects = ([int(self.subjects)] if isinstance(self.subjects, str)
                        else self.subjects)
            dataset = UciHarDataset(subjects=subjects)
            units = list(dataset.units())
            payload["UCI HAR"] = {
                name: round(100 * sum(evaluate(method, units).values())
                            / len(units), 2)
                for name, method in self._methods().items()
            }
        self.save(payload, "activity.json")
        print(payload)
        return payload


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="pamap2,uci")
    ap.add_argument("--subject", default=None)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--out_dir", default="result")
    args = ap.parse_args()
    ActivityPipeline(datasets=args.datasets.split(","),
                     subjects=args.subject, iterations=args.iterations,
                     out_dir=args.out_dir).run()


if __name__ == "__main__":
    _main()
