from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, ClassVar


@dataclass
class FrameDataValue:
    date: str
    time: str
    depth: float
    bit_depth: float
    wob: float
    rpm: float
    qpdm: float
    torque: float
    spp: float
    mw_in: float
    hook_load: float

    FIELD_MAPPING: ClassVar[dict[str, str]] = {
        "Date": "date",
        "Time": "time",
        "Depth": "depth",
        "BitDep": "bit_depth",
        "WOB": "wob",
        "RPM": "rpm",
        "Qpdm": "qpdm",
        "Torque": "torque",
        "SPP": "spp",
        "MWIn": "mw_in",
        "HookLoad": "hook_load",
    }

    @classmethod
    def from_api_payload(cls, payload: dict[str, Any]) -> "FrameDataValue":
        normalized = {}
        for source_key, target_key in cls.FIELD_MAPPING.items():
            if source_key not in payload:
                raise KeyError(f"missing field: {source_key}")
            normalized[target_key] = payload[source_key]

        return cls(
            date=str(normalized["date"]),
            time=str(normalized["time"]),
            depth=float(normalized["depth"]),
            bit_depth=float(normalized["bit_depth"]),
            wob=float(normalized["wob"]),
            rpm=float(normalized["rpm"]),
            qpdm=float(normalized["qpdm"]),
            torque=float(normalized["torque"]),
            spp=float(normalized["spp"]),
            mw_in=float(normalized["mw_in"]),
            hook_load=float(normalized["hook_load"]),
        )

    def timestamp_text(self) -> str:
        return f"{self.date} {self.time}"

    def timestamp_datetime(self) -> datetime:
        return datetime.strptime(self.timestamp_text(), "%Y-%m-%d %H:%M:%S")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_internal_dict(cls, payload: dict[str, Any]) -> "FrameDataValue":
        return cls(
            date=str(payload["date"]),
            time=str(payload["time"]),
            depth=float(payload["depth"]),
            bit_depth=float(payload["bit_depth"]),
            wob=float(payload["wob"]),
            rpm=float(payload["rpm"]),
            qpdm=float(payload["qpdm"]),
            torque=float(payload["torque"]),
            spp=float(payload["spp"]),
            mw_in=float(payload["mw_in"]),
            hook_load=float(payload["hook_load"]),
        )
