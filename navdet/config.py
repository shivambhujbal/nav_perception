"""Loading of the YAML configs (classes, camera, dataset)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
WEIGHTS_DIR = REPO_ROOT / "model_weights"  # trained .pt files and their exports


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass(frozen=True)
class ClassSpec:
    id: int
    name: str
    display: str
    real_size_m: float
    dim: str  # "height" | "width"
    on_ground: bool
    aliases: tuple = ()
    size_rel_sigma: Optional[float] = None  # None -> DistanceParams default


@dataclass
class ClassRegistry:
    classes: List[ClassSpec]
    _lookup: Dict[str, ClassSpec] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for c in self.classes:
            for key in (c.name, c.display, *c.aliases):
                self._lookup[_norm(key)] = c

    @property
    def names(self) -> List[str]:
        return [c.name for c in self.classes]

    def resolve(self, name: str) -> Optional[ClassSpec]:
        """Map any model/dataset class name (or alias) to a target class, else None."""
        return self._lookup.get(_norm(name))


def _norm(s: str) -> str:
    return s.strip().lower().replace("-", "_").replace(" ", "_")


def load_classes(path: str | Path = CONFIG_DIR / "detection_classes.yaml") -> ClassRegistry:
    raw = load_yaml(path)["classes"]
    specs = [
        ClassSpec(
            id=i,
            name=c["name"],
            display=c.get("display", c["name"]),
            real_size_m=float(c["real_size_m"]),
            dim=c.get("dim", "height"),
            on_ground=bool(c.get("on_ground", False)),
            aliases=tuple(c.get("aliases", [])),
            size_rel_sigma=c.get("size_rel_sigma"),
        )
        for i, c in enumerate(raw)
    ]
    return ClassRegistry(specs)
