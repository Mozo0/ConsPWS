"""Result serialization."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RESULT_DIR = Path("result")


def save_json(payload: Any, name: str, out_dir: str | Path = RESULT_DIR) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path
