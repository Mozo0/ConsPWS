"""Synthetic attribution pipeline (Table S1 / clean-syn-heavy)."""
from __future__ import annotations

import argparse

from dataset.synthetic import SyntheticDataset
from method.conspws import ConsPWS
from method.selector import StructuralChoice
from pipeline.base import BasePipeline
from pipeline.common import evaluate


class SyntheticPipeline(BasePipeline):
    name = "synthetic"

    def __init__(self, tiers=("clean", "syn", "heavy"), seeds=(0,),
                 iterations: int = 10, stay_prob: float = 0.85,
                 out_dir: str = "result") -> None:
        super().__init__(out_dir)
        self.tiers = tuple(tiers)
        self.seeds = tuple(seeds)
        self.iterations = iterations
        self.stay_prob = stay_prob

    def run(self) -> dict:
        dataset = SyntheticDataset(tiers=self.tiers, seeds=self.seeds)
        methods = {
            "PWS": ConsPWS("PWS", iterations=self.iterations,
                           accuracy_min=0.5),
            "Diag": ConsPWS("Diag", iterations=self.iterations,
                            accuracy_min=0.5, stay_prob=self.stay_prob),
            "Hard": ConsPWS("Hard", iterations=self.iterations,
                            accuracy_min=0.5, stay_prob=self.stay_prob),
            "Soft": ConsPWS("Soft", iterations=self.iterations,
                            accuracy_min=0.5, stay_prob=self.stay_prob),
            "SC": StructuralChoice(iterations=self.iterations,
                                   accuracy_min=0.5,
                                   stay_prob=self.stay_prob),
        }
        scores = {name: {} for name in methods}
        units = list(dataset.units())
        for method_name, method in methods.items():
            scores[method_name] = evaluate(method, units)

        payload = {}
        for tier in self.tiers:
            names = [u.name for u in units if u.meta.get("tier") == tier]
            if not names:
                continue
            payload[tier] = {
                method: round(100 * sum(scores[method][n] for n in names)
                              / len(names), 2)
                for method in methods
            }
        self.save(payload, "synthetic.json")
        print(payload)
        return payload


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="clean,syn,heavy")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--out_dir", default="result")
    args = ap.parse_args()
    SyntheticPipeline(
        tiers=args.tiers.split(","),
        seeds=[int(s) for s in args.seeds.split(",")],
        iterations=args.iterations, out_dir=args.out_dir).run()


if __name__ == "__main__":
    _main()
