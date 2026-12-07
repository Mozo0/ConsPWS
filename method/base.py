"""Abstract algorithm interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from func.types import Unit


class BaseMethod(ABC):
    """Transductive sequence label model.

    Every method receives the weak votes, the support graph and the class
    prior of one unit, and returns a decoded state path.
    """

    name: str = "method"

    @abstractmethod
    def predict(self, unit: Unit) -> np.ndarray:
        raise NotImplementedError
