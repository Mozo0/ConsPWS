from __future__ import annotations

import csv
import itertools
import json
import random
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np


FRAME_FIELDS = [
    "date",
    "time",
    "depth",
    "bit_depth",
    "wob",
    "rpm",
    "qpdm",
    "torque",
    "spp",
    "mw_in",
    "hook_load",
]

DEFAULT_ATTR_RANGES: dict[str, tuple[float, float]] = {
    "wob": (0.0, 30.0),
    "rpm": (0.0, 120.0),
    "qpdm": (0.0, 60.0),
    "torque": (0.0, 40.0),
    "spp": (0.0, 30.0),
    "hook_load": (900.0, 1300.0),
}

DEFAULT_FIXED_ATTRS: dict[str, float] = {
    "depth": 3000.0,
    "bit_depth": 3000.0,
    "mw_in": 1.2,
}


@dataclass
class AttributeRegime:
    """Per-attribute dynamics of a state.

    kind:
      stay   - value hovers inside [entry_lo, entry_hi]
      rise   - value ramps from entry interval up to exit interval
      fall   - value ramps from entry interval down to exit interval
      ignore - attribute unconstrained (free random walk)
    """

    attr: str
    kind: str
    entry_lo: float
    entry_hi: float
    exit_lo: float
    exit_hi: float
    noise: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AttributeRegime":
        return cls(**payload)


@dataclass
class StateSpec:
    name: str
    regimes: dict[str, AttributeRegime] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "regimes": {attr: reg.to_dict() for attr, reg in self.regimes.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StateSpec":
        return cls(
            name=payload["name"],
            regimes={
                attr: AttributeRegime.from_dict(reg)
                for attr, reg in payload["regimes"].items()
            },
        )


@dataclass
class RuleCondition:
    """One condition of a weak labeler.

    op: in_range | above | below | rising | falling
    """

    attr: str
    op: str
    lo: float | None = None
    hi: float | None = None

    def describe(self) -> str:
        if self.op == "in_range":
            return f"{self.attr} in [{self.lo:.3g},{self.hi:.3g}]"
        if self.op == "above":
            return f"{self.attr} >= {self.lo:.3g}"
        if self.op == "below":
            return f"{self.attr} <= {self.hi:.3g}"
        return self.op

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RuleCondition":
        return cls(**payload)


@dataclass
class WeakLabelerSpec:
    """Serializable weak labeler definition (rules replace evaluator logic)."""

    name: str
    state_label: str
    weight: float
    conditions: list[RuleCondition] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state_label": self.state_label,
            "weight": self.weight,
            "conditions": [cond.to_dict() for cond in self.conditions],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WeakLabelerSpec":
        return cls(
            name=payload["name"],
            state_label=payload["state_label"],
            weight=payload["weight"],
            conditions=[RuleCondition.from_dict(c) for c in payload["conditions"]],
        )


class WeakLabeler:
    """Runnable weak labeler entity; rules are instantiated from a spec."""

    def __init__(self, spec: WeakLabelerSpec):
        self.spec = spec
        self._last_vals: dict[str, float] = {}

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def state_label(self) -> str:
        return self.spec.state_label

    @property
    def weight(self) -> float:
        return self.spec.weight

    def evaluate(self, attrs: dict[str, float]) -> tuple[float, str] | None:
        reasons: list[str] = []
        passed = True
        for cond in self.spec.conditions:
            value = attrs.get(cond.attr)
            if value is None:
                passed = False
                break
            if cond.op == "rising":
                prev = self._last_vals.get(cond.attr)
                if prev is None or value - prev <= 1e-6:
                    passed = False
                    break
            elif cond.op == "falling":
                prev = self._last_vals.get(cond.attr)
                if prev is None or prev - value <= 1e-6:
                    passed = False
                    break
            elif cond.op == "above":
                if value < cond.lo:
                    passed = False
                    break
            elif cond.op == "below":
                if value > cond.hi:
                    passed = False
                    break
            elif cond.op == "in_range":
                if value < cond.lo or value > cond.hi:
                    passed = False
                    break
            reasons.append(cond.describe())
        for attr, value in attrs.items():
            self._last_vals[attr] = value
        if not passed:
            return None
        return (self.weight, "; ".join(reasons))


@dataclass
class SyntheticConfig:
    seed: int = 0
    name: str = "syn_default"
    num_states: int = 6
    num_frames: int = 600
    frame_seconds: int = 10
    start_date: str = "2026-08-01"
    start_time: str = "00:00:00"
    levels: int = 3
    attr_ranges: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_ATTR_RANGES)
    )
    fixed_attrs: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_FIXED_ATTRS)
    )
    stay_prob: float = 0.5
    rise_fall_prob: float = 0.35
    ignore_prob: float = 0.15
    noise_scale: float = 0.04
    gap_frac: float = 0.5
    stay_in_state_prob: float = 0.85
    min_dwell: int = 8
    max_dwell: int = 60
    rules_per_state_min: int = 1
    rules_per_state_max: int = 2
    conditions_per_rule_min: int = 2
    conditions_per_rule_max: int = 4
    threshold_jitter: float = 0.15
    wrong_attr_prob: float = 0.1
    wrong_range_prob: float = 0.1
    target_precision: float = 0.7
    min_recall: float = 0.05
    weight_min: float = 2.5
    weight_max: float = 5.0
    extra_edge_prob: float = 0.25
    min_out_degree: int = 2

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["attr_ranges"] = {
            attr: list(bounds) for attr, bounds in self.attr_ranges.items()
        }
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SyntheticConfig":
        payload = dict(payload)
        valid_fields = {f.name for f in fields(cls)}
        payload = {key: value for key, value in payload.items() if key in valid_fields}
        payload["attr_ranges"] = {
            attr: tuple(bounds) for attr, bounds in payload["attr_ranges"].items()
        }
        return cls(**payload)


@dataclass
class SyntheticDataset:
    name: str
    config: SyntheticConfig
    states: list[StateSpec]
    edges: list[tuple[str, str]]
    rules: list[WeakLabelerSpec]
    frames: list[dict[str, Any]]
    stats: dict[str, Any] = field(default_factory=dict)

    def state_by_name(self) -> dict[str, StateSpec]:
        return {state.name: state for state in self.states}

    def weak_labeler_entities(self) -> list[WeakLabeler]:
        return [WeakLabeler(spec) for spec in self.rules]

    def save(self, out_dir: str | Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "config": self.config.to_dict(),
            "states": [state.to_dict() for state in self.states],
            "edges": [[a, b] for a, b in self.edges],
            "rules": [rule.to_dict() for rule in self.rules],
            "stats": self.stats,
        }
        (out_dir / "dataset.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.write_frames_csv(out_dir / "frames.csv")
        return out_dir

    def write_frames_csv(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as csv_file:
            fieldnames = FRAME_FIELDS + ["expected_state"]
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.frames)

    @classmethod
    def load(cls, in_dir: str | Path) -> "SyntheticDataset":
        in_dir = Path(in_dir)
        payload = json.loads((in_dir / "dataset.json").read_text(encoding="utf-8"))
        frames: list[dict[str, Any]] = []
        with (in_dir / "frames.csv").open("r", encoding="utf-8", newline="") as csv_file:
            for row in csv.DictReader(csv_file):
                frames.append(dict(row))
        return cls(
            name=payload["name"],
            config=SyntheticConfig.from_dict(payload["config"]),
            states=[StateSpec.from_dict(s) for s in payload["states"]],
            edges=[(a, b) for a, b in payload["edges"]],
            rules=[WeakLabelerSpec.from_dict(r) for r in payload["rules"]],
            frames=frames,
            stats=payload.get("stats", {}),
        )




def _level_bounds(cfg: SyntheticConfig, attr: str, level: int) -> tuple[float, float]:
    glo, ghi = cfg.attr_ranges[attr]
    width = (ghi - glo) / cfg.levels
    return glo + level * width, glo + (level + 1) * width


def _sample_regimes(cfg: SyntheticConfig, rng: random.Random) -> dict[str, AttributeRegime]:
    regimes: dict[str, AttributeRegime] = {}
    for attr, (glo, ghi) in cfg.attr_ranges.items():
        width = ghi - glo
        noise = cfg.noise_scale * width
        roll = rng.random()
        kind = "ignore"
        if roll < cfg.stay_prob:
            kind = "stay"
        elif roll < cfg.stay_prob + cfg.rise_fall_prob:
            kind = "rise" if rng.random() < 0.5 else "fall"

        if kind == "ignore":
            regimes[attr] = AttributeRegime(attr, "ignore", glo, glo, ghi, ghi, noise)
            continue

        entry_level = rng.randrange(cfg.levels)
        if kind == "rise" and entry_level >= cfg.levels - 1:
            kind = "stay"
            exit_level = entry_level
        elif kind == "fall" and entry_level <= 0:
            kind = "stay"
            exit_level = entry_level
        elif kind == "rise":
            exit_level = rng.randrange(entry_level + 1, cfg.levels)
        elif kind == "fall":
            exit_level = rng.randrange(0, entry_level)
        else:
            exit_level = entry_level
        if exit_level == entry_level:
            kind = "stay"

        entry_lo, entry_hi = _level_bounds(cfg, attr, entry_level)
        exit_lo, exit_hi = _level_bounds(cfg, attr, exit_level)
        regimes[attr] = AttributeRegime(
            attr,
            kind,
            entry_lo=entry_lo,
            entry_hi=entry_hi,
            exit_lo=exit_lo,
            exit_hi=exit_hi,
            noise=noise,
        )
    return regimes


def _regimes_compatible(
    cfg: SyntheticConfig, reg_a: AttributeRegime, reg_b: AttributeRegime
) -> bool:
    if reg_a.kind == "ignore" or reg_b.kind == "ignore":
        return True
    glo, ghi = cfg.attr_ranges[reg_a.attr]
    level_width = (ghi - glo) / cfg.levels
    gap = max(
        0.0,
        reg_b.entry_lo - reg_a.exit_hi,
        reg_a.exit_lo - reg_b.entry_hi,
    )
    return gap <= cfg.gap_frac * level_width


def _pair_compatible(cfg: SyntheticConfig, a: StateSpec, b: StateSpec) -> bool:
    for attr in cfg.attr_ranges:
        if not _regimes_compatible(cfg, a.regimes[attr], b.regimes[attr]):
            return False
    return True


def _violation_distance(cfg: SyntheticConfig, a: StateSpec, b: StateSpec) -> float:
    total = 0.0
    for attr in cfg.attr_ranges:
        reg_a, reg_b = a.regimes[attr], b.regimes[attr]
        if reg_a.kind == "ignore" or reg_b.kind == "ignore":
            continue
        glo, ghi = cfg.attr_ranges[attr]
        level_width = (ghi - glo) / cfg.levels
        gap = max(
            0.0,
            reg_b.entry_lo - reg_a.exit_hi,
            reg_a.exit_lo - reg_b.entry_hi,
        )
        total += max(0.0, gap - cfg.gap_frac * level_width) / level_width
    return total


def _nudge_toward(cfg: SyntheticConfig, target: StateSpec, source: StateSpec) -> None:
    """Move target's entry level one step toward source's exit level per attr."""
    for attr in cfg.attr_ranges:
        reg_src = source.regimes[attr]
        reg_tgt = target.regimes[attr]
        if reg_src.kind == "ignore" or reg_tgt.kind == "ignore":
            continue
        glo, ghi = cfg.attr_ranges[attr]
        width = (ghi - glo) / cfg.levels
        exit_center = (reg_src.exit_lo + reg_src.exit_hi) / 2
        entry_center = (reg_tgt.entry_lo + reg_tgt.entry_hi) / 2
        if abs(exit_center - entry_center) < width:
            continue
        delta = 1 if exit_center > entry_center else -1
        target_level = max(0, min(cfg.levels - 1, round((entry_center - glo) / width) + delta))
        new_lo, new_hi = _level_bounds(cfg, attr, target_level)
        reg_tgt.entry_lo = new_lo
        reg_tgt.entry_hi = new_hi
        if reg_tgt.kind == "stay":
            reg_tgt.exit_lo = new_lo
            reg_tgt.exit_hi = new_hi


def _build_graph(
    cfg: SyntheticConfig, states: list[StateSpec], rng: random.Random
) -> list[tuple[str, str]]:
    """Symmetric, semantically continuous graph; repaired to be connected, then sparsified."""

    def compatible(a: StateSpec, b: StateSpec) -> bool:
        return _pair_compatible(cfg, a, b) and _pair_compatible(cfg, b, a)

    pairs: set[tuple[str, str]] = set()
    for i, a in enumerate(states):
        for b in states[i + 1 :]:
            if compatible(a, b):
                pairs.add((a.name, b.name))

    for _ in range(200):
        parent = {s.name: s.name for s in states}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x: str, y: str) -> None:
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for a, b in pairs:
            union(a, b)
        components: dict[str, list[str]] = {}
        for s in states:
            components.setdefault(find(s.name), []).append(s.name)
        if len(components) == 1:
            break
        comp_list = list(components.values())
        best: tuple[float, StateSpec, StateSpec] | None = None
        for i in range(len(comp_list)):
            for j in range(i + 1, len(comp_list)):
                for name_a in comp_list[i]:
                    for name_b in comp_list[j]:
                        a = next(s for s in states if s.name == name_a)
                        b = next(s for s in states if s.name == name_b)
                        dist = _violation_distance(cfg, a, b) + _violation_distance(cfg, b, a)
                        if best is None or dist < best[0]:
                            best = (dist, a, b)
        if best is None:
            break
        _, a, b = best
        _nudge_toward(cfg, b, a)
        _nudge_toward(cfg, a, b)
        pairs = {(x, y) for x, y in pairs if compatible(next(s for s in states if s.name == x), next(s for s in states if s.name == y))}
        if compatible(a, b):
            pairs.add((a.name, b.name))

    if not pairs:
        for i in range(len(states) - 1):
            pairs.add((states[i].name, states[i + 1].name))

    adjacency: dict[str, set[str]] = {s.name: set() for s in states}
    for a, b in pairs:
        adjacency[a].add(b)
        adjacency[b].add(a)

    tree: list[tuple[str, str]] = []
    visited: set[str] = {states[0].name}
    queue: deque[str] = deque([states[0].name])
    while queue:
        node = queue.popleft()
        for nbr in sorted(adjacency[node]):
            if nbr not in visited:
                visited.add(nbr)
                tree.append((node, nbr))
                queue.append(nbr)

    kept: set[tuple[str, str]] = set(tree)
    remaining = sorted(pairs - kept)
    rng.shuffle(remaining)
    degree: dict[str, int] = {s.name: 0 for s in states}
    for a, b in kept:
        degree[a] += 1
        degree[b] += 1
    for a, b in remaining:
        if rng.random() < cfg.extra_edge_prob or min(degree[a], degree[b]) < cfg.min_out_degree:
            kept.add((a, b))
            degree[a] += 1
            degree[b] += 1

    parent = {s.name: s.name for s in states}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for a, b in kept:
        union(a, b)
    components: dict[str, list[str]] = {}
    for s in states:
        components.setdefault(find(s.name), []).append(s.name)
    comp_list = [sorted(names) for names in components.values()]
    for i in range(len(comp_list) - 1):
        a = comp_list[i][0]
        b = comp_list[i + 1][0]
        kept.add((a, b))
        kept.add((b, a))

    edges = sorted(kept)
    return edges


def _sample_dwell(cfg: SyntheticConfig, rng: random.Random) -> int:
    dwell = cfg.min_dwell
    while dwell < cfg.max_dwell and rng.random() < cfg.stay_in_state_prob:
        dwell += 1
    return dwell


def _bfs_path(adjacency: dict[str, set[str]], src: str, dst: str) -> list[str]:
    if src == dst:
        return [src]
    prev: dict[str, str | None] = {src: None}
    queue: deque[str] = deque([src])
    while queue:
        node = queue.popleft()
        for nbr in sorted(adjacency[node]):
            if nbr not in prev:
                prev[nbr] = node
                if nbr == dst:
                    path = [dst]
                    cur = dst
                    while prev[cur] is not None:
                        path.append(prev[cur])  # type: ignore[arg-type]
                        cur = prev[cur]  # type: ignore[assignment]
                    return list(reversed(path))
                queue.append(nbr)
    return [src, dst]


def _generate_segments(
    cfg: SyntheticConfig, adjacency: dict[str, set[str]], rng: random.Random
) -> list[tuple[str, int]]:
    names = list(adjacency.keys())
    state0 = names[0]
    adjacency_with_self = {
        name: set(nbrs) | {name} for name, nbrs in adjacency.items()
    }

    segments: list[tuple[str, int]] = []
    current = state0
    visited = {state0}
    for target in names[1:]:
        if target in visited:
            continue
        path = _bfs_path(adjacency_with_self, current, target)
        for hop in path:
            segments.append((hop, _sample_dwell(cfg, rng)))
            visited.add(hop)
        current = path[-1]

    total = sum(d for _, d in segments)
    while total < cfg.num_frames:
        nbrs = sorted(adjacency_with_self[current])
        if len(nbrs) == 1:
            nxt = current
        else:
            candidates = [n for n in nbrs if n != current]
            nxt = rng.choice(candidates) if candidates else current
        dwell = min(_sample_dwell(cfg, rng), cfg.num_frames - total)
        segments.append((nxt, dwell))
        current = nxt
        total += dwell

    return segments


def _init_value(cfg: SyntheticConfig, reg: AttributeRegime, rng: random.Random) -> float:
    if reg.kind == "ignore":
        glo, ghi = cfg.attr_ranges[reg.attr]
        return (glo + ghi) / 2 + rng.gauss(0.0, reg.noise)
    return (reg.entry_lo + reg.entry_hi) / 2 + rng.gauss(0.0, reg.noise)


def _step_value(
    cfg: SyntheticConfig, reg: AttributeRegime, prev: float, progress: float, rng: random.Random
) -> float:
    noise = rng.gauss(0.0, reg.noise)
    if reg.kind == "ignore":
        glo, ghi = cfg.attr_ranges[reg.attr]
        return min(max(prev + noise, glo), ghi)
    if reg.kind == "stay":
        center = (reg.entry_lo + reg.entry_hi) / 2
        value = prev + 0.35 * (center - prev) + noise
        return min(max(value, reg.entry_lo - reg.noise), reg.entry_hi + reg.noise)
    if reg.kind == "rise":
        target = reg.entry_lo + (reg.exit_hi - reg.entry_lo) * progress
        return min(max(target + noise, reg.entry_lo - reg.noise), reg.exit_hi + reg.noise)
    if reg.kind == "fall":
        target = reg.entry_hi - (reg.entry_hi - reg.exit_lo) * progress
        return min(max(target + noise, reg.exit_lo - reg.noise), reg.entry_hi + reg.noise)
    return prev


def _generate_frames(
    cfg: SyntheticConfig, segments: list[tuple[str, int]], states: dict[str, StateSpec]
) -> list[dict[str, Any]]:
    rng = random.Random(cfg.seed ^ 0x5F5F)
    start_dt = datetime.strptime(f"{cfg.start_date} {cfg.start_time}", "%Y-%m-%d %H:%M:%S")
    values: dict[str, float] = {}
    frames: list[dict[str, Any]] = []
    frame_index = 0
    for state_name, dwell in segments:
        regs = states[state_name].regimes
        if not values:
            values = {attr: _init_value(cfg, reg, rng) for attr, reg in regs.items()}
        for step in range(dwell):
            progress = step / max(dwell, 1)
            values = {
                attr: _step_value(cfg, reg, values[attr], progress, rng)
                for attr, reg in regs.items()
            }
            date_str = start_dt.strftime("%Y-%m-%d")
            time_str = start_dt.strftime("%H:%M:%S")
            row: dict[str, Any] = dict(cfg.fixed_attrs)
            row.update({attr: round(values[attr], 3) for attr in cfg.attr_ranges})
            row.update({"date": date_str, "time": time_str, "expected_state": state_name})
            frames.append(row)
            frame_index += 1
            start_dt += timedelta(seconds=cfg.frame_seconds)
    return frames[: cfg.num_frames]


def _condition_from_regime(
    cfg: SyntheticConfig, attr: str, reg: AttributeRegime, rng: random.Random
) -> RuleCondition:
    glo, ghi = cfg.attr_ranges[attr]
    level_width = (ghi - glo) / cfg.levels
    jitter = cfg.threshold_jitter * level_width
    if reg.kind == "stay":
        lo = max(glo, reg.entry_lo - rng.uniform(0.0, jitter))
        hi = min(ghi, reg.entry_hi + rng.uniform(0.0, jitter))
        return RuleCondition(attr, "in_range", lo=round(lo, 3), hi=round(hi, 3))
    if reg.kind == "rise":
        if rng.random() < 0.5:
            return RuleCondition(attr, "rising")
        lo = reg.entry_lo + 0.5 * (reg.exit_hi - reg.entry_lo)
        hi = min(ghi, reg.exit_hi + rng.uniform(0.0, jitter))
        return RuleCondition(attr, "in_range", lo=round(lo, 3), hi=round(hi, 3))
    if reg.kind == "fall":
        if rng.random() < 0.5:
            return RuleCondition(attr, "falling")
        lo = max(glo, reg.exit_lo - rng.uniform(0.0, jitter))
        hi = reg.entry_hi - 0.5 * (reg.entry_hi - reg.exit_lo)
        return RuleCondition(attr, "in_range", lo=round(lo, 3), hi=round(hi, 3))
    return _random_range_condition(cfg, attr, rng)


def _random_range_condition(cfg: SyntheticConfig, attr: str, rng: random.Random) -> RuleCondition:
    glo, ghi = cfg.attr_ranges[attr]
    lo = rng.uniform(glo, ghi - 1e-6)
    hi = min(ghi, lo + rng.uniform(0.05, 0.5) * (ghi - glo))
    return RuleCondition(attr, "in_range", lo=round(lo, 3), hi=round(hi, 3))


def _perturb_condition(
    cfg: SyntheticConfig, cond: RuleCondition, rng: random.Random
) -> RuleCondition:
    if cond.op == "rising":
        return RuleCondition(cond.attr, "falling")
    if cond.op == "falling":
        return RuleCondition(cond.attr, "rising")
    if cond.op != "in_range":
        return cond
    glo, ghi = cfg.attr_ranges[cond.attr]
    width = (ghi - glo) / cfg.levels
    shift = rng.uniform(-0.5, 0.5) * width
    lo = max(glo, (cond.lo or glo) + shift)
    hi = min(ghi, (cond.hi or ghi) + shift)
    return RuleCondition(cond.attr, "in_range", lo=round(lo, 3), hi=round(hi, 3))


def _empirical_bands(
    cfg: SyntheticConfig, state: StateSpec, frames: list[dict[str, Any]]
) -> dict[str, tuple[float, float]]:
    """Per-attr central 5%-95% value band over the state's own frames."""
    state_values: dict[str, list[float]] = {attr: [] for attr in cfg.attr_ranges}
    for row in frames:
        if row["expected_state"] == state.name:
            for attr in cfg.attr_ranges:
                state_values[attr].append(float(row[attr]))
    bands: dict[str, tuple[float, float]] = {}
    for attr, values in state_values.items():
        if len(values) >= 4:
            bands[attr] = (
                float(np.quantile(values, 0.05)),
                float(np.quantile(values, 0.95)),
            )
    return bands


def _eval_conditions(
    cfg: SyntheticConfig,
    conditions: list[RuleCondition],
    frames: list[dict[str, Any]],
    state_name: str,
) -> tuple[float, float]:
    """Vectorized empirical (precision, recall) of a condition conjunction."""
    values = {
        attr: np.asarray([float(row[attr]) for row in frames], dtype=np.float64)
        for attr in cfg.attr_ranges
    }
    is_state = np.asarray(
        [row["expected_state"] == state_name for row in frames], dtype=bool
    )
    mask = np.ones(len(frames), dtype=bool)
    for cond in conditions:
        vals = values[cond.attr]
        if cond.op == "in_range":
            mask &= (vals >= cond.lo) & (vals <= cond.hi)
        elif cond.op == "above":
            mask &= vals >= cond.lo
        elif cond.op == "below":
            mask &= vals <= cond.hi
        elif cond.op == "rising":
            mask &= np.concatenate([[False], vals[1:] > vals[:-1]])
        elif cond.op == "falling":
            mask &= np.concatenate([[False], vals[1:] < vals[:-1]])
    fires = int(mask.sum())
    correct = int((mask & is_state).sum())
    precision = correct / fires if fires else 0.0
    recall = correct / max(1, int(is_state.sum()))
    return precision, recall


def _condition_pool(
    cfg: SyntheticConfig, state: StateSpec, frames: list[dict[str, Any]]
) -> list[RuleCondition]:
    """Candidate conditions: empirical bands per attr + directional trends."""
    pool: list[RuleCondition] = []
    for attr, (lo, hi) in _empirical_bands(cfg, state, frames).items():
        pool.append(RuleCondition(attr, "in_range", lo=round(lo, 3), hi=round(hi, 3)))
        kind = state.regimes[attr].kind if attr in state.regimes else "ignore"
        if kind == "rise":
            pool.append(RuleCondition(attr, "rising"))
        elif kind == "fall":
            pool.append(RuleCondition(attr, "falling"))
    return pool


def _perturb_condition_for_tier(
    cfg: SyntheticConfig, cond: RuleCondition, rng: random.Random
) -> RuleCondition:
    """Inject tier-specific noise: wrong attr or perturbed range/direction."""
    if rng.random() < cfg.wrong_attr_prob:
        attr = rng.choice(list(cfg.attr_ranges))
        return _random_range_condition(cfg, attr, rng)
    if rng.random() < cfg.wrong_range_prob:
        return _perturb_condition(cfg, cond, rng)
    return cond


def _make_rules(
    cfg: SyntheticConfig,
    states: list[StateSpec],
    rng: random.Random,
    frames: list[dict[str, Any]],
) -> list[WeakLabelerSpec]:
    """Precision-targeted rule induction with tier-specific noise injection.

    Base rules are induced deterministically (per-state rng seeded from the
    dataset seed) by enumerating conjunctions of empirical-band / directional
    conditions and keeping those with precision >= target_precision and recall
    >= min_recall. Because the base induction does not consume the main rng
    stream, all noise tiers share the same base rules for a given seed and
    differ only through wrong_attr/wrong_range perturbations, which makes the
    benchmark difficulty monotonic and interpretable.
    """
    rules: list[WeakLabelerSpec] = []
    for state_index, state in enumerate(states):
        base_rng = random.Random(cfg.seed * 131 + state_index)
        pool = _condition_pool(cfg, state, frames)
        candidates: list[tuple[float, float, tuple[RuleCondition, ...]]] = []
        for k in range(cfg.conditions_per_rule_min, cfg.conditions_per_rule_max + 1):
            for combo in itertools.combinations(pool, k):
                precision, recall = _eval_conditions(cfg, list(combo), frames, state.name)
                candidates.append((precision, recall, combo))
        candidates.sort(key=lambda item: (-item[0], -item[1], len(item[2])))

        target_num = base_rng.randint(cfg.rules_per_state_min, cfg.rules_per_state_max)
        picked: list[tuple[RuleCondition, ...]] = []
        seen_combos: set[frozenset[tuple[str, str]]] = set()
        for precision, recall, combo in candidates:
            if len(picked) >= target_num:
                break
            if precision < cfg.target_precision or recall < cfg.min_recall:
                continue
            signature = frozenset((cond.attr, cond.op) for cond in combo)
            if signature in seen_combos:
                continue
            picked.append(combo)
            seen_combos.add(signature)
        if not picked and candidates:
            picked.append(candidates[0][2])

        for idx, combo in enumerate(picked):
            conditions = [
                _perturb_condition_for_tier(cfg, cond, rng) for cond in combo
            ]
            rules.append(
                WeakLabelerSpec(
                    name=f"WL_{state.name}_R{idx}",
                    state_label=state.name,
                    weight=round(base_rng.uniform(cfg.weight_min, cfg.weight_max), 2),
                    conditions=conditions,
                )
            )
    return rules


def generate_dataset(cfg: SyntheticConfig) -> SyntheticDataset:
    rng = random.Random(cfg.seed)
    states = [
        StateSpec(name=f"S{i}", regimes=_sample_regimes(cfg, rng))
        for i in range(cfg.num_states)
    ]
    edges = _build_graph(cfg, states, rng)
    adjacency: dict[str, set[str]] = {s.name: set() for s in states}
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    segments = _generate_segments(cfg, adjacency, rng)
    frames = _generate_frames(cfg, segments, {s.name: s for s in states})
    rules = _make_rules(cfg, states, rng, frames)

    state_counts: dict[str, int] = {}
    for row in frames:
        state_counts[row["expected_state"]] = state_counts.get(row["expected_state"], 0) + 1

    stats = {
        "num_frames": len(frames),
        "num_states": len(states),
        "num_edges": len(edges),
        "num_rules": len(rules),
        "state_counts": state_counts,
        "graph_density": round(len(edges) / max(1, len(states) * (len(states) - 1) / 2), 3),
    }
    return SyntheticDataset(
        name=cfg.name,
        config=cfg,
        states=states,
        edges=edges,
        rules=rules,
        frames=frames,
        stats=stats,
    )
