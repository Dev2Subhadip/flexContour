"""Local project files (plain JSON). The source CSV is referenced, never copied or uploaded."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from .export import _json_default
from .pipeline import default_cfg


def fingerprint(path: str) -> dict:
    st = os.stat(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return dict(path=str(Path(path).resolve()), size=st.st_size, mtime=st.st_mtime, sha256=h.hexdigest())


def check_source(src: dict | None) -> tuple[str, str]:
    """('ok' | 'missing' | 'changed' | 'none', message)."""
    if not src:
        return "none", "No source recording referenced."
    if not os.path.exists(src["path"]):
        return "missing", f"Source file not found: {src['path']}"
    st = os.stat(src["path"])
    if st.st_size == src.get("size") and st.st_mtime == src.get("mtime"):
        return "ok", "Source file matches the saved reference."
    if fingerprint(src["path"])["sha256"] == src.get("sha256"):
        return "ok", "Source file content matches (timestamp differs)."
    return "changed", "Source file content has CHANGED since the project was saved; results may differ."


def merge(base, over):
    """Recursively overlay a saved project on current defaults (tolerates older/newer files)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        free_form = k in ("overrides", "source") or not isinstance(out.get(k), dict)
        out[k] = copy.deepcopy(v) if free_form or not isinstance(v, dict) else merge(out[k], v)
    return out


def save_project(cfg: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, indent=2, default=_json_default), encoding="utf-8")


def load_project(path: str) -> dict:
    return merge(default_cfg(), json.loads(Path(path).read_text(encoding="utf-8")))
