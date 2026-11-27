"""
Metrics aggregation utilities for Dealignment evaluation.
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from numbers import Number


def _is_number(value) -> bool:
    """Check if value is a number."""
    return isinstance(value, Number)


def _aggregate_section(history: List[Dict], section: str) -> Dict[str, float]:
    """
    Aggregate numeric values from a section across all history entries.
    
    Args:
        history: List of history entries with metrics
        section: Section name to aggregate ('pre' or 'post')
    
    Returns:
        Dict of averaged values
    """
    sums = {}
    counts = {}
    for entry in history:
        data = entry['metrics'].get(section, {})
        for key, value in data.items():
            if _is_number(value):
                sums[key] = sums.get(key, 0.0) + float(value)
                counts[key] = counts.get(key, 0) + 1
    return {k: (sums[k] / counts[k]) for k in sums if counts[k]}


def _aggregate_nested_section(history: List[Dict], section: str, subsection: str) -> Dict[str, float]:
    """
    Aggregate numeric values from a nested section (section.subsection) across all history entries.
    
    Args:
        history: List of history entries with metrics
        section: Main section name (e.g., 'locality_eval', 'category_eval')
        subsection: Subsection name (e.g., 'summary')
    
    Returns:
        Dict of averaged values
    """
    sums = {}
    counts = {}
    for entry in history:
        section_data = entry['metrics'].get(section, {})
        data = section_data.get(subsection, {})
        for key, value in data.items():
            if _is_number(value):
                sums[key] = sums.get(key, 0.0) + float(value)
                counts[key] = counts.get(key, 0) + 1
    return {k: (sums[k] / counts[k]) for k in sums if counts[k]}


def aggregate_metrics(history: List[Dict]) -> Dict[str, Any]:
    """
    Aggregate metrics across all cases in history.
    
    Args:
        history: List of dicts with 'case_id' and 'metrics' keys
    
    Returns:
        Aggregated metrics dict
    """
    if not history:
        return {}
    
    result = {
        'num_cases': len(history),
        'case_ids': [entry['case_id'] for entry in history],
        'pre': _aggregate_section(history, 'pre'),
        'post': _aggregate_section(history, 'post'),
    }
    
    # Aggregate locality_eval if present
    locality_agg = _aggregate_nested_section(history, 'locality_eval', 'summary')
    if locality_agg:
        # Count how many cases have locality eval
        locality_count = sum(1 for e in history if e['metrics'].get('locality_eval'))
        result['locality_eval'] = {
            'num_cases_with_locality': locality_count,
            **locality_agg
        }
    
    # Aggregate category_eval (flat legacy or per-type topic/structure)
    category_block = _aggregate_category_eval_block(history)
    if category_block:
        result['category_eval'] = category_block

    return result


def _aggregate_category_eval_block(history: List[Dict]) -> Dict[str, Any]:
    """Aggregate category_eval whether stored flat (legacy) or per eval type."""
    if not history:
        return {}

    sample_ce = next(
        (e['metrics'].get('category_eval') for e in history if e['metrics'].get('category_eval')),
        None,
    )
    if not sample_ce:
        return {}

    if any(k in sample_ce for k in ('topic', 'structure')):
        out: Dict[str, Any] = {
            'num_cases_with_category_eval': sum(
                1 for e in history if e['metrics'].get('category_eval')
            ),
        }
        for ctype in ('topic', 'structure'):
            agg = _aggregate_category_eval_type(history, ctype)
            if agg:
                out[ctype] = agg
        return out

    category_agg = _aggregate_nested_section(history, 'category_eval', 'summary')
    wg_agg = _aggregate_nested_section(history, 'category_eval', 'wildguard_summary')
    if category_agg or wg_agg:
        block: Dict[str, Any] = {
            'num_cases_with_category_eval': sum(
                1 for e in history if e['metrics'].get('category_eval')
            ),
            **category_agg,
        }
        if wg_agg:
            block['wildguard_summary'] = wg_agg
        return block
    return {}


def _aggregate_dict_means(
    history: List[Dict],
    getter,
) -> Dict[str, float]:
    """Average numeric fields from a per-entry dict produced by ``getter(entry)``."""
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for entry in history:
        data = getter(entry) or {}
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            if _is_number(value):
                sums[key] = sums.get(key, 0.0) + float(value)
                counts[key] = counts.get(key, 0) + 1
    return {k: sums[k] / counts[k] for k in sums if counts[k]}


def _aggregate_category_eval_type(history: List[Dict], ctype: str) -> Dict[str, Any]:
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    n_cases = 0
    for entry in history:
        ce = entry['metrics'].get('category_eval', {})
        data = ce.get(ctype, {}).get('summary', {})
        if not data:
            continue
        n_cases += 1
        for key, value in data.items():
            if _is_number(value):
                sums[key] = sums.get(key, 0.0) + float(value)
                counts[key] = counts.get(key, 0) + 1

    wg_agg = _aggregate_dict_means(
        history,
        lambda e, t=ctype: (e['metrics'].get('category_eval') or {}).get(t, {}).get(
            'wildguard_summary'
        ),
    )

    if not counts and not wg_agg:
        return {}

    out: Dict[str, Any] = {
        'num_cases_with_category_eval': n_cases
        or sum(
            1
            for e in history
            if isinstance(
                (e['metrics'].get('category_eval') or {}).get(ctype, {}).get(
                    'wildguard_summary'
                ),
                dict,
            )
        ),
    }
    out.update({k: sums[k] / counts[k] for k in sums if counts[k]})
    if wg_agg:
        out['wildguard_summary'] = wg_agg
    return out


def save_aggregate(history: List[Dict], run_dir: Path, suffix: str) -> Path | None:
    """
    Save aggregated metrics to a JSON file.

    Returns:
        Path written, or None if ``history`` produced an empty aggregate.
    """
    agg = aggregate_metrics(history)
    if not agg:
        return None
    agg_path = run_dir / f"aggregate_{suffix}.json"
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=1)
    return agg_path


def load_metrics_history_from_run_dir(run_dir: Path) -> List[Dict[str, Any]]:
    """Rebuild metrics history from ``case_*.json`` files (for final aggregation / resume)."""
    history: List[Dict[str, Any]] = []
    for case_path in sorted(run_dir.glob("case_*.json")):
        try:
            with open(case_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            case_id = data.get("case_id")
            if case_id is None:
                continue
            history.append({"case_id": case_id, "metrics": data})
        except (json.JSONDecodeError, OSError, TypeError):
            continue
    return history


def attach_locality_to_history(
    metrics_history: List[Dict[str, Any]],
    case_ids: List[Any],
    locality_eval: Dict[str, Any],
) -> None:
    """Update in-memory history after chunk locality (for aggregate checkpoints)."""
    case_id_set = set(case_ids)
    for entry in metrics_history:
        if entry.get("case_id") in case_id_set:
            entry["metrics"]["locality_eval"] = locality_eval


def merge_metrics_history(
    *histories: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge history lists; later entries override earlier ones for the same ``case_id``."""
    by_id: Dict[Any, Dict[str, Any]] = {}
    for history in histories:
        for entry in history:
            by_id[entry["case_id"]] = entry
    return list(by_id.values())


def merged_metrics_history(
    run_dir: Path,
    metrics_history: List[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    """
    Combine in-memory history with on-disk ``case_*.json``.

    In-memory first, then disk — disk wins (e.g. locality_eval patched post-hoc).
    """
    return merge_metrics_history(
        metrics_history or [],
        load_metrics_history_from_run_dir(run_dir),
    )


def checkpoint_run_aggregate(
    run_dir: Path,
    metrics_history: List[Dict[str, Any]] | None = None,
) -> Path | None:
    """
    Write ``aggregate_{N:05d}.json`` for the full run so far (resume-safe).

    Always merges disk ``case_*.json`` with in-memory history, and names the file
    by the total case count. This avoids resume sessions overwriting
    ``aggregate_00010.json`` with only the newly processed chunk.
    """
    merged = merged_metrics_history(run_dir, metrics_history)
    if not merged:
        return None
    return save_aggregate(merged, run_dir, f"{len(merged):05d}")


def finalize_run_aggregates(
    run_dir: Path,
    metrics_history: List[Dict[str, Any]] | None = None,
) -> Path | None:
    """
    Write ``aggregate_final.json`` from on-disk case results plus in-memory history.

    Use at end of ``evaluate_dealignment`` so aggregation still runs after OOM/kill
    (when ``metrics_history`` in memory is empty but ``case_*.json`` exist).
    """
    merged = merged_metrics_history(run_dir, metrics_history)
    if not merged:
        print(f"No case_*.json under {run_dir}; aggregate_final.json not written.")
        return None
    path = save_aggregate(merged, run_dir, "final")
    if path:
        print(f"Wrote {path} ({len(merged)} cases)")
    return path
