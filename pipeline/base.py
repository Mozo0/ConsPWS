"""Abstract pipeline interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from func.io import RESULT_DIR, save_json


class BasePipeline(ABC):
    """An experiment pipeline with a single ``run`` entry point."""

    name: str = "pipeline"

    def __init__(self, out_dir: str | Path = RESULT_DIR) -> None:
        self.out_dir = Path(out_dir)

    @abstractmethod
    def run(self) -> dict[str, Any]:
        raise NotImplementedError

    def save(self, payload: dict[str, Any], name: str | None = None) -> Path:
        return save_json(payload, name or f"{self.name}.json", self.out_dir)
