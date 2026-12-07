"""PAMAP2 parsing and window-feature utilities (plan_02 candidate 2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

ACTIVITY_NAMES = {
    1: "lying", 2: "sitting", 3: "standing", 4: "walking",
    5: "running", 6: "cycling", 7: "nordic_walking",
    12: "ascending_stairs", 13: "descending_stairs",
    16: "vacuum_cleaning", 17: "ironing", 24: "rope_jumping",
}

ACCEL_COLS = {"hand": [4, 5, 6], "chest": [21, 22, 23], "ankle": [38, 39, 40]}
GYRO_COLS = {"hand": [7, 8, 9], "chest": [24, 25, 26], "ankle": [41, 42, 43]}
HR_COL = 2
TIMESTAMP_COL = 0
ACTIVITY_COL = 1


def load_subject(path: str | Path) -> pd.DataFrame:
    """Load one PAMAP2 .dat file (space/tab separated, NaN for missing)."""
    df = pd.read_csv(
        path, sep=r"\s+", header=None, na_values=["NaN", "nan"],
        dtype=np.float64, engine="c",
    )
    df.columns = [f"c{i}" for i in range(df.shape[1])]
    return df


def activity_runs(df: pd.DataFrame) -> list[tuple[int, int, int]]:
    """Return [(activity_id, start_index, end_index_exclusive)] for the
    largest contiguous runs of each activity (ignoring transient 0)."""
    acts = df.iloc[:, ACTIVITY_COL].to_numpy(dtype=int)
    runs: list[tuple[int, int, int]] = []
    start = None
    cur = None
    for i, a in enumerate(acts):
        if a != cur:
            if cur is not None and cur != 0 and start is not None and i - start >= 100:
                runs.append((cur, start, i))
            cur = a
            start = i
    if cur is not None and cur != 0 and start is not None and len(acts) - start >= 100:
        runs.append((cur, start, len(acts)))
    return runs


def _interp(series: pd.Series) -> np.ndarray:
    x = series.to_numpy(dtype=float)
    n = len(x)
    idx = np.arange(n)
    good = ~np.isnan(x)
    if good.sum() == 0:
        return np.zeros(n)
    return np.interp(idx, idx[good], x[good])


def window_features(df: pd.DataFrame, win: int = 1000,
                    step: int | None = None,
                    ) -> tuple[np.ndarray, list[int], list[str]]:
    """Extract fixed-width windows (default 10 s at 100 Hz) with features.

    Returns (feature_matrix, window_activity_labels, feature_names).
    Missing sensor values are linearly interpolated within each window.
    Windows with a majority-transient (activity 0) label are dropped.
    """
    if step is None:
        step = win
    n = len(df)
    starts = range(0, n - win + 1, step)
    cols = {}
    mag = {}
    for sensor, cix in ACCEL_COLS.items():
        for j, ax in enumerate(["x", "y", "z"]):
            cols[f"acc_{sensor}_{ax}"] = _interp(df.iloc[:, cix[j]])
        mag[sensor] = np.sqrt(
            cols[f"acc_{sensor}_x"] ** 2 + cols[f"acc_{sensor}_y"] ** 2
            + cols[f"acc_{sensor}_z"] ** 2)
        gyx = [_interp(df.iloc[:, g]) for g in GYRO_COLS[sensor]]
        cols[f"gyro_{sensor}_mag"] = np.sqrt(gyx[0] ** 2 + gyx[1] ** 2 + gyx[2] ** 2)
    hr = _interp(df.iloc[:, HR_COL])
    acts = df.iloc[:, ACTIVITY_COL].to_numpy(dtype=int)

    feature_names = []
    rows = []
    labels = []
    for s in starts:
        e = s + win
        seg_acts = acts[s:e]
        counts = np.bincount(seg_acts[seg_acts >= 0])
        if len(counts) == 0:
            continue
        lab = int(np.argmax(counts))
        if lab not in ACTIVITY_NAMES:
            continue  # transient or non-protocol activity -> drop
        feat = []
        for sensor in ["hand", "chest", "ankle"]:
            for ax in ["x", "y", "z"]:
                v = cols[f"acc_{sensor}_{ax}"][s:e]
                feat.extend([v.mean(), v.std()])
            m = mag[sensor][s:e]
            feat.extend([m.mean(), m.std()])
            mmean = m.mean()
            for ax in ["x", "y", "z"]:
                feat.append(float(cols[f"acc_{sensor}_{ax}"][s:e].mean() / (mmean + 1e-9)))
            det = m - m.mean()
            zcr = float(np.sum((det[:-1] * det[1:]) < 0) / max(1, len(det) - 1))
            feat.append(zcr)
            feat.append(float(np.std(np.diff(m))))
            g = cols[f"gyro_{sensor}_mag"][s:e]
            feat.append(g.mean())
            freqs, psd = welch(m - m.mean(), fs=100.0,
                               nperseg=min(256, win))
            dom = freqs[np.argmax(psd)] if len(psd) else 0.0
            feat.append(float(dom))
        feat.append(hr[s:e].mean())
        if not feature_names:
            for sensor in ["hand", "chest", "ankle"]:
                for ax in ["x", "y", "z"]:
                    feature_names += [f"acc_{sensor}_{ax}_mean",
                                      f"acc_{sensor}_{ax}_std"]
                feature_names += [f"mag_{sensor}_mean", f"mag_{sensor}_std",
                                  f"grav_{sensor}_x", f"grav_{sensor}_y",
                                  f"grav_{sensor}_z", f"zcr_{sensor}",
                                  f"energy_{sensor}", f"gyro_{sensor}_mean",
                                  f"domfreq_{sensor}"]
            feature_names.append("hr_mean")
        rows.append(feat)
        labels.append(lab)
    return np.asarray(rows, dtype=float), labels, feature_names
