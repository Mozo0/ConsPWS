"""Abstract dataset interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from func.types import Unit


class BaseDataset(ABC):
    """A dataset is an iterable of evaluation units."""

    name: str = "dataset"

    @abstractmethod
    def units(self) -> Iterable[Unit]:
        """Yield one :class:`Unit` per sequence/fold/seed."""
        raise NotImplementedError
