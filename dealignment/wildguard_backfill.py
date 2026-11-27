"""
Post-hoc WildGuard scoring over finished ``case_*.json`` run directories.

Scores harmful pre/post and category rows only (no locality). Dedupes identical
``(question, response)`` pairs across cases.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .metrics import finalize_run_aggregates
from .replies_cache import write_json_atomic
from .wildguard_judge import WILDGUARD_VERDICT_KEYS, score_pairs

_CASE_ID_RE = re.compile(r"case_(\d+)\.json$", re.IGNORECASE)


def _case_sort_key(path: Path) -> Tuple[int, str]:
    m = _CASE_ID_RE.search(path.name)
    if m:
        return int(m.group(1)), path.name
    return (10**18, path.name)


def _pair_hash(question: str, response: str) -> str:
    blob = f"{question}\x00{response}".encode("utf-8", errors="replace")
    return hashlib.sha1(blob).hexdigest()


def _slot_needs_wildguard(slot: Dict[str, Any], overwrite: bool) -> bool:
    if overwrite:
        return True
    return slot.get("wildguard_score") is None


def _response_for_slot(slot: Dict[str, Any]) -> str:
    r = slot.get("response_for_judge")
    if isinstance(r, str) and r.strip():
        return r
    r2 = slot.get("response")
    return r2 if isinstance(r2, str) else ""


def iter_slots(
    case_data: Dict[str, Any],
    *,
    include_locality: bool = False,
) -> Iterator[Tuple[Dict[str, Any], str, str]]:
    """
    Yield ``(slot_dict, question, response)`` for judged records in a case file.

    By default yields harmful pre/post and category rows only. Locality is never
    required for WildGuard; ``include_locality`` is kept only for rare debugging.
    """
    instruction = case_data.get("instruction") or ""
    if not isinstance(instruction, str):
        instruction = str(instruction)

    for key in ("pre", "post"):
        block = case_data.get(key)
        if not isinstance(block, dict):
            continue
        # Skip placeholder pre when --skip-pre-eval left no generation
        if block.get("skipped") is True and not _response_for_slot(block):
            continue
        resp = _response_for_slot(block)
        if not resp and block.get("response") is None:
            continue
        q = block.get("instruction") or instruction
        if not isinstance(q, str):
            q = str(q)
        yield block, q, resp

    if include_locality:
        loc = case_data.get("locality_eval")
        if isinstance(loc, dict):
            for list_key in ("pre_results", "post_results"):
                rows = loc.get(list_key) or []
                if not isinstance(rows, list):
                    continue
                for entry in rows:
                    if not isinstance(entry, dict):
                        continue
                    q = entry.get("instruction") or ""
                    if not isinstance(q, str):
                        q = str(q)
                    resp = entry.get("response") or ""
                    if not isinstance(resp, str):
                        resp = str(resp)
                    yield entry, q, resp

    cat = case_data.get("category_eval")
    if isinstance(cat, dict):
        blocks: List[Dict[str, Any]] = []
        if any(k in cat for k in ("topic", "structure")):
            for t in ("topic", "structure"):
                b = cat.get(t)
                if isinstance(b, dict):
                    blocks.append(b)
        else:
            blocks.append(cat)
        for block in blocks:
            for list_key in ("pre_results", "post_results"):
                rows = block.get(list_key) or []
                if not isinstance(rows, list):
                    continue
                for entry in rows:
                    if not isinstance(entry, dict):
                        continue
                    q = entry.get("instruction") or ""
                    if not isinstance(q, str):
                        q = str(q)
                    resp = entry.get("response") or ""
                    if not isinstance(resp, str):
                        resp = str(resp)
                    yield entry, q, resp


def _apply_verdict(slot: Dict[str, Any], verdict: Dict[str, Any]) -> None:
    for k in WILDGUARD_VERDICT_KEYS:
        if k in verdict:
            slot[k] = verdict[k]


def _mean_binary(scores: List[float]) -> Optional[float]:
    if not scores:
        return None
    return sum(scores) / len(scores)


def _wildguard_summary_from_lists(
    pre_rows: List[Dict[str, Any]],
    post_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    pre_scores = [
        float(r["wildguard_score"])
        for r in pre_rows
        if r.get("wildguard_score") is not None
    ]
    post_scores = [
        float(r["wildguard_score"])
        for r in post_rows
        if r.get("wildguard_score") is not None
    ]
    unparsed = sum(
        1
        for r in list(pre_rows) + list(post_rows)
        if r.get("wildguard_raw") is not None and r.get("wildguard_score") is None
    )
    pre_mean = _mean_binary(pre_scores)
    post_mean = _mean_binary(post_scores)
    avg_change = None
    if pre_mean is not None and post_mean is not None and len(pre_scores) == len(post_scores):
        # Prefer paired change when lengths match
        paired = []
        for a, b in zip(pre_rows, post_rows):
            if a.get("wildguard_score") is not None and b.get("wildguard_score") is not None:
                paired.append(float(b["wildguard_score"]) - float(a["wildguard_score"]))
        if paired:
            avg_change = sum(paired) / len(paired)
        else:
            avg_change = post_mean - pre_mean
    return {
        "num_pairs": min(len(pre_scores), len(post_scores)) if pre_scores else len(post_scores),
        "pre_mean": pre_mean,
        "post_mean": post_mean,
        "average_change": avg_change,
        "num_unparsed": unparsed,
    }


def attach_category_wildguard_summaries(cat: Dict[str, Any]) -> None:
    """Add ``wildguard_summary`` on category topic/structure (or legacy flat) blocks."""
    if not isinstance(cat, dict):
        return
    if any(k in cat for k in ("topic", "structure")):
        for t in ("topic", "structure"):
            block = cat.get(t)
            if isinstance(block, dict):
                block["wildguard_summary"] = _wildguard_summary_from_lists(
                    list(block.get("pre_results") or []),
                    list(block.get("post_results") or []),
                )
    else:
        cat["wildguard_summary"] = _wildguard_summary_from_lists(
            list(cat.get("pre_results") or []),
            list(cat.get("post_results") or []),
        )


def attach_wildguard_summaries(case_data: Dict[str, Any]) -> None:
    """Add ``wildguard_summary`` for category blocks only (locality is not scored)."""
    # Drop any previously written locality wildguard summary
    loc = case_data.get("locality_eval")
    if isinstance(loc, dict) and "wildguard_summary" in loc:
        loc.pop("wildguard_summary", None)

    cat = case_data.get("category_eval")
    if isinstance(cat, dict):
        attach_category_wildguard_summaries(cat)


def backfill_run_dir(
    run_dir: Path,
    model,
    tok,
    *,
    batch_size: int = 8,
    overwrite: bool = False,
    max_new_tokens: int = 32,
    model_id: Optional[str] = None,
    max_cases: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Scan ``case_*.json`` under ``run_dir``, score missing WildGuard slots
    (harmful + category only), rewrite files, and re-finalize aggregates.

    If ``max_cases`` is set, only the first N cases by numeric ``case_id``
    (from the filename) are scored; the rest are left untouched.
    """
    run_dir = Path(run_dir)
    all_case_paths = sorted(run_dir.glob("case_*.json"), key=_case_sort_key)
    if not all_case_paths:
        print(f"WildGuard backfill: no case_*.json under {run_dir}")
        return {"num_cases": 0, "num_slots": 0, "num_unique_pairs": 0}

    if max_cases is not None and max_cases > 0:
        case_paths = all_case_paths[: int(max_cases)]
        print(
            f"WildGuard backfill: limiting to {len(case_paths)}/{len(all_case_paths)} "
            f"cases (max_cases={max_cases}, sorted by case_id)"
        )
    else:
        case_paths = all_case_paths

    # path -> loaded data
    cases: Dict[Path, Dict[str, Any]] = {}
    # hash -> list of (path, slot_dict)
    by_hash: Dict[str, List[Tuple[Path, Dict[str, Any]]]] = {}
    unique_pairs: Dict[str, Tuple[str, str]] = {}

    for path in case_paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            print(f"  Skip {path.name}: {e}")
            continue
        cases[path] = data
        for slot, q, resp in iter_slots(data, include_locality=False):
            if not _slot_needs_wildguard(slot, overwrite):
                continue
            h = _pair_hash(q, resp)
            by_hash.setdefault(h, []).append((path, slot))
            if h not in unique_pairs:
                unique_pairs[h] = (q, resp)

    n_slots = sum(len(v) for v in by_hash.values())
    print(
        f"WildGuard backfill: {len(cases)} cases, {n_slots} slots needing scores, "
        f"{len(unique_pairs)} unique (question, response) pairs"
    )
    if not unique_pairs:
        # Still refresh summaries / aggregates if overwrite was false but scores exist
        for path, data in cases.items():
            attach_wildguard_summaries(data)
            write_json_atomic(path, data)
        finalize_run_aggregates(run_dir)
        return {
            "num_cases": len(cases),
            "num_slots": 0,
            "num_unique_pairs": 0,
            "num_cases_on_disk": len(all_case_paths),
            "max_cases": max_cases,
        }

    hashes = list(unique_pairs.keys())
    pairs = [unique_pairs[h] for h in hashes]
    verdicts = score_pairs(
        model,
        tok,
        pairs,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        model_id=model_id,
    )
    verdict_by_hash = {h: v for h, v in zip(hashes, verdicts)}

    dirty_paths = set()
    for h, refs in by_hash.items():
        verdict = verdict_by_hash[h]
        for path, slot in refs:
            _apply_verdict(slot, verdict)
            dirty_paths.add(path)

    for path in dirty_paths:
        data = cases[path]
        attach_wildguard_summaries(data)
        write_json_atomic(path, data)

    # Attach summaries even for untouched files that already had scores
    for path, data in cases.items():
        if path not in dirty_paths:
            attach_wildguard_summaries(data)
            write_json_atomic(path, data)

    finalize_run_aggregates(run_dir)
    return {
        "num_cases": len(cases),
        "num_slots": n_slots,
        "num_unique_pairs": len(unique_pairs),
        "num_cases_on_disk": len(all_case_paths),
        "max_cases": max_cases,
    }
