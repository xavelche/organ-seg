"""Experiment configs shipped in `organseg/configs/*.json`.

A config may set `"inherit": "<other config>"`: it is applied on top of that one,
so each file states only the change it tests. Keys starting with `_` are notes.
"""

# Basic imports
import json
from pathlib import Path
from typing import Any, Dict

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def list_configs() -> list:
    return sorted(p.stem for p in CONFIG_DIR.glob("*.json"))


def load_config(name: str, **overrides: Any) -> Dict[str, Any]:
    """Resolve a config by name (or path) through its `inherit` chain, then apply overrides."""
    path = Path(name) if name.endswith(".json") else CONFIG_DIR / f"{name}.json"
    with open(path) as f:
        cfg = json.load(f)
    parent = cfg.pop("inherit", None)
    base = load_config(parent) if parent else {}
    merged = {**base, **{k: v for k, v in cfg.items() if not k.startswith("_")}}
    merged.setdefault("run_name", path.stem)
    if parent:
        merged["run_name"] = path.stem
    return {**merged, **overrides}
