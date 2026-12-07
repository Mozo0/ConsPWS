"""Shared pipeline helpers."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from func.metrics import accuracy
from func.types import Unit
from method.base import BaseMethod


def evaluate(method: BaseMethod, units: Iterable[Unit]) -> dict[str, float]:
    return {unit.name: accuracy(method.predict(unit), unit.truth)
            for unit in units}


def group_mean(scores: dict[str, float],
               unit_meta: dict[str, dict]) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for name, value in scores.items():
        group = unit_meta[name].get("group", "all")
        buckets[group].append(value)
    return {group: {"n": len(values),
                    "accuracy": round(100 * float(np.mean(values)), 2)}
            for group, values in buckets.items()}
