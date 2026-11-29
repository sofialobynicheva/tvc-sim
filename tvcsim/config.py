"""Load the rocket configuration from YAML.

The config is kept as a plain nested dict (cfg["rocket"]["dry_mass_kg"]) so it is
obvious where every number comes from. `overrides` lets tests and the gain sweep change
a few values without editing the file, e.g.
    load_config(overrides={"environment": {"air_density_kgpm3": 0.0}})
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

# Repo root = the folder that contains tvcsim/. Relative paths in the config
# (like the .eng file) are resolved from here, so runs work from any directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "rocket.yaml"

# Sections that must exist. Each later milestone adds to this list.
REQUIRED_SECTIONS = ["rocket", "aero", "motor", "tvc", "sensors", "controller", "disturbances", "environment", "sim"]


def deep_merge(base: dict, overrides: dict) -> dict:
    """Return a copy of `base` with `overrides` merged in (nested dicts are merged, not replaced)."""
    out = copy.deepcopy(base)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Read the YAML config, apply overrides, check required sections, return a dict."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = deep_merge(cfg, overrides or {})

    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"Config {path} is missing section(s): {missing}")

    # Resolve the motor file relative to the repo root.
    eng = Path(cfg["motor"]["eng_file"])
    if not eng.is_absolute():
        eng = REPO_ROOT / eng
    cfg["motor"]["eng_file"] = str(eng)
    return cfg
