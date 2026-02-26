from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass(frozen=True)
class Config:
    raw: Dict[str, Any]
    target: Dict[str, Any]
    split: Dict[str, Any]
    features: Dict[str, Any]
    models: Dict[str, Any]
    output: Dict[str, Any]
    project: Dict[str, Any]

    @staticmethod
    def load(path: str | Path) -> "Config":
        p = Path(path)
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        return Config(
            raw=data.get("data", {}),
            target=data.get("target", {}),
            split=data.get("split", {}),
            features=data.get("features", {}),
            models=data.get("models", {}),
            output=data.get("output", {}),
            project=data.get("project", {}),
        )
