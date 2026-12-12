"""Small shared helpers."""
from __future__ import annotations

import tempfile
from pathlib import Path

import yaml


def portable_data_yaml(data: str | Path) -> str:
    """Return a data.yaml whose `path` points at the yaml's own folder.

    Lets the same dataset folder be built on Windows and trained on Kaggle
    without editing paths."""
    data = Path(data).resolve()
    cfg = yaml.safe_load(open(data, encoding="utf-8"))
    if Path(str(cfg.get("path", ""))).exists():
        return str(data)
    cfg["path"] = data.parent.as_posix()
    out = Path(tempfile.gettempdir()) / f"navdet_{data.parent.name}.yaml"
    out.write_text(yaml.safe_dump(cfg))
    return str(out)


def parse_overrides(pairs) -> dict:
    """['lr0=0.005', 'mosaic=0.5'] -> {'lr0': 0.005, 'mosaic': 0.5}"""
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out
