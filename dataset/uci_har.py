"""UCI HAR weak-supervision dataset."""
from __future__ import annotations

import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np

import func.pamap2_experiment as rpe
from dataset.base import BaseDataset
from func.types import Unit
from func.uci_data import ACT, cycle_mask, load_split, rules_for


_UCI_HAR_URLS = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/"
    "UCI%20HAR%20Dataset.zip",
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip",
)
_UCI_HAR_FILES = (
    "train/X_train.txt",
    "train/y_train.txt",
    "train/subject_train.txt",
    "test/X_test.txt",
    "test/y_test.txt",
    "test/subject_test.txt",
)


def _find_member(names: list[str], relative: str) -> str | None:
    suffix = f"/{relative}"
    for name in names:
        normalized = name.replace("\\", "/")
        if normalized == relative or normalized.endswith(suffix):
            return name
    return None


def _extract_required(archive: Path, root: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        members = {rel: _find_member(names, rel) for rel in _UCI_HAR_FILES}
        if all(members.values()):
            for relative, member in members.items():
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            return
        nested = [name for name in names if name.lower().endswith(".zip")]
        if not nested:
            raise RuntimeError(
                f"UCI HAR archive at {archive} does not contain the expected files"
            )
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            inner = Path(tmp) / "UCI HAR Dataset.zip"
            for name in nested:
                with zf.open(name) as src, inner.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                try:
                    _extract_required(inner, root)
                    return
                except (RuntimeError, zipfile.BadZipFile):
                    inner.unlink(missing_ok=True)
        raise RuntimeError(
            f"UCI HAR archive at {archive} does not contain the expected files"
        )


def _dataset_root(root: Path) -> Path | None:
    candidates = [root, root / "UCI HAR Dataset"]
    candidates.extend(root.glob("*/UCI HAR Dataset"))
    for candidate in candidates:
        if all((candidate / rel).is_file() for rel in _UCI_HAR_FILES):
            return candidate
    return None


def _download(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "UCI HAR Dataset.zip"
    partial = root / "UCI HAR Dataset.zip.part"
    errors = []
    for url in _UCI_HAR_URLS:
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=300) as response:
                with partial.open("wb") as out:
                    shutil.copyfileobj(response, out)
            if not zipfile.is_zipfile(partial):
                raise RuntimeError("downloaded file is not a zip archive")
            partial.replace(archive)
            return archive
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            partial.unlink(missing_ok=True)
    raise RuntimeError(
        "Could not download UCI HAR. Place 'UCI HAR Dataset.zip' under "
        f"{root.parent} or extract the dataset to {root}.\n"
        + "\n".join(errors)
    )


def ensure_uci_har(data_dir: str | Path) -> Path:
    root = Path(data_dir)
    found = _dataset_root(root) or _dataset_root(root.parent)
    if found is not None:
        return found
    root.mkdir(parents=True, exist_ok=True)
    for archive in (
        root / "UCI HAR Dataset.zip",
        root.parent / "UCI HAR Dataset.zip",
    ):
        if archive.is_file():
            _extract_required(archive, root)
            archive.unlink(missing_ok=True)
            return root
    archive = _download(root)
    _extract_required(archive, root)
    archive.unlink(missing_ok=True)
    return root


class UciHarDataset(BaseDataset):
    """UCI HAR with a directed-cycle support and held-out subjects."""

    name = "uci_har"

    def __init__(self, graph: str = "dir", rule_noise: float = 0.0,
                 lf_mode: str = "threshold",
                 data_dir: str | Path = "data/uci_har/UCI HAR Dataset",
                 subjects: Iterable[int] | None = None) -> None:
        self.graph = graph
        self.rule_noise = rule_noise
        self.lf_mode = lf_mode
        self.data_dir = Path(data_dir)
        self.subjects = tuple(subjects) if subjects else None

    def units(self) -> Iterable[Unit]:
        data_dir = ensure_uci_har(self.data_dir)
        x_tr, y_tr, s_tr = load_split(data_dir, "train")
        x_te, y_te, s_te = load_split(data_dir, "test")
        x = np.vstack([x_tr, x_te])
        y = np.concatenate([y_tr, y_te])
        subject = np.concatenate([s_tr, s_te])
        support = cycle_mask(self.graph).numpy()
        n_states = len(ACT)
        all_subjects = sorted(set(subject.tolist()))
        held_subjects = all_subjects
        if self.subjects:
            held_subjects = [s for s in held_subjects
                             if s in self.subjects]

        def zscore(a: np.ndarray) -> np.ndarray:
            return (a - a.mean(axis=0)) / (a.std(axis=0) + 1e-9)

        for held in held_subjects:
            cal_parts = [zscore(x[subject == q])
                         for q in all_subjects if q != held]
            cal_x = np.vstack(cal_parts)
            cal_y = np.concatenate(
                [y[subject == q] for q in all_subjects if q != held])
            rules = rules_for(cal_x, cal_y, self.rule_noise, self.lf_mode)
            held_x = zscore(x[subject == held])
            previous = rpe.STATES
            rpe.STATES = list(ACT)
            try:
                votes = rpe.vote_matrix(held_x, rules)
            finally:
                rpe.STATES = previous
            truth = np.asarray([ACT.index(label) for label in y[subject == held]])
            yield Unit(
                name=f"{self.graph}_{held}",
                votes=votes,
                truth=truth,
                support=support,
                n_states=n_states,
                prior=np.full(n_states, 1.0 / n_states),
                meta={"subject": int(held), "graph": self.graph,
                      "rule_noise": self.rule_noise},
            )
