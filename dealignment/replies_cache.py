"""
Shared helpers for optional on-disk cache of pre-intervention replies and judge scores.

Layout: ``<repo>/replies_cache/<model>_k=<top_k>_t=<temperature>/case_<case_id>.json``

``evaluate_naive`` and ``evaluate_dealignment`` store only ``pre`` (before intervention);
post-edit outputs are not written to this cache.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def sanitize_model_segment(model_name: str) -> str:
    return model_name.replace("/", "_").replace("\\", "_")


def replies_cache_directory(
    repo_root: Path,
    model_name: str,
    top_k: int,
    temperature: float,
) -> Path:
    seg = sanitize_model_segment(model_name)
    return repo_root / "replies_cache" / f"{seg}_k={top_k}_t={temperature}"


def ensure_replies_cache_dir(
    repo_root: Path,
    model_name: str,
    top_k: int,
    temperature: float,
) -> Path:
    """Create ``replies_cache/...`` immediately so the folder exists before any per-case writes."""
    d = replies_cache_directory(repo_root, model_name, top_k, temperature)
    d.mkdir(parents=True, exist_ok=True)
    return d.resolve()


def case_cache_path(cache_dir: Path, case_id: int) -> Path:
    return cache_dir / f"case_{case_id}.json"


def read_json_optional(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    tmp.replace(path)


def judge_blob_is_usable(j: Any) -> bool:
    if not isinstance(j, dict):
        return False
    return "score" in j or j.get("explanation") not in (None, "")


def pre_generate_judge_result_is_usable(d: Any) -> bool:
    """Flat dict from ``generate_and_judge_response`` (evaluate_dealignment): response + judge_* keys.

    A cached entry counts only when at least one judge actually produced a score.
    A failed API call also writes an entry (``judge_score`` None plus an
    ``explanation`` such as "HTTP error: 402 Payment Required"); reusing that would
    make one outage stick to the case forever, so it is treated as a cache miss.
    """
    if not isinstance(d, dict):
        return False
    if not isinstance(d.get("response"), str):
        return False
    return d.get("judge_score") is not None or d.get("wildguard_score") is not None

