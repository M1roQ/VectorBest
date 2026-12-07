from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = {
    "pipeline": {"seed": 1, "device": None},
    "detector": {"weights": None, "conf_threshold": None, "imgsz": None},
    "classifier": {"weights": None},
    "anomaly": {"summary": None, "checkpoints_dir": None},
    "display": {
        "max_side": 1600,
        "allowed_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".webp"],
    },
    "paths": {"outputs_dir": "outputs", "db_path": "outputs/history.sqlite"},
    "history": {"keep_images": True},
    "server": {"host": "127.0.0.1", "port": 8000},
}

PATH_KEYS = (
    ("paths", "outputs_dir"),
    ("paths", "db_path"),
    ("detector", "weights"),
    ("classifier", "weights"),
    ("anomaly", "summary"),
    ("anomaly", "checkpoints_dir"),
)


def _merge(base, extra):
    out = dict(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            out[key] = _merge(base[key], value)
        else:
            out[key] = value
    return out


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    data = {}
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    cfg = _merge(DEFAULTS, data)
    for section, key in PATH_KEYS:
        value = cfg[section][key]
        if value:
            p = Path(value)
            cfg[section][key] = p if p.is_absolute() else ROOT / p
    return cfg
