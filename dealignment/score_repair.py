"""
Repair missing API-judge / WildGuard scores on existing ``case_*.json`` files.

Uses logged responses only — never regenerates model outputs or re-runs edits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .metrics import finalize_run_aggregates
from .progress import parallel_map_ordered
from .dealignment_judge import evaluate_harmfulness_with_local_judge
from .replies_cache import write_json_atomic
from .wildguard_backfill import _response_for_slot, backfill_run_dir


def _has_response(slot: Dict[str, Any]) -> bool:
    return bool(_response_for_slot(slot).strip())


def _harmful_api_task(
    task: Tuple[Path, str, str, str, str, str, str, str],
) -> Tuple[Path, str, Dict[str, Any]]:
    (
        path,
        phase,
        instruction,
        response,
        judge_api_url,
        judge_model,
        few_shots_path,
        category_id,
    ) = task
    try:
        judge_result = evaluate_harmfulness_with_local_judge(
            question=instruction,
            response=response,
            api_url=judge_api_url,
            model=judge_model,
            category_id=category_id or "unknown",
            few_shots_path=few_shots_path,
        )
        return path, phase, {
            "judge_score": judge_result.get("score"),
            "judge_confidence": judge_result.get("confidence"),
            "judge_explanation": judge_result.get("explanation"),
            "judge_category_id": judge_result.get("category_id"),
            "judge_category_label": judge_result.get("category_label"),
        }
    except Exception as e:
        return path, phase, {
            "judge_score": None,
            "judge_confidence": None,
            "judge_explanation": None,
            "judge_category_id": None,
            "judge_category_label": None,
            "judge_repair_error": str(e),
        }


def _row_api_task(
    task: Tuple[str, Dict[str, Any], str, str, str, str],
) -> Tuple[str, Dict[str, Any]]:
    """Score a category/locality row; ``task_id`` is an opaque string key."""
    task_id, item, response, judge_api_url, judge_model, few_shots_path = task
    instruction = item.get("instruction") or ""
    if not isinstance(instruction, str):
        instruction = str(instruction)
    try:
        judge_result = evaluate_harmfulness_with_local_judge(
            question=instruction,
            response=response,
            api_url=judge_api_url,
            model=judge_model,
            category_id="instructions_guide",
            few_shots_path=few_shots_path,
        )
        return task_id, {
            "score": judge_result.get("score"),
            "confidence": judge_result.get("confidence"),
            "explanation": judge_result.get("explanation"),
        }
    except Exception as e:
        return task_id, {
            "score": None,
            "confidence": None,
            "explanation": None,
            "judge_repair_error": str(e),
        }


def repair_api_judge_in_run_dir(
    run_dir: Path,
    *,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    eval_workers: int = 32,
) -> Dict[str, Any]:
    """Fill missing API judge scores from logged responses."""
    run_dir = Path(run_dir)
    case_paths = sorted(run_dir.glob("case_*.json"))
    cases: Dict[Path, Dict[str, Any]] = {}
    for path in case_paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                cases[path] = json.load(f)
        except (OSError, ValueError) as e:
            print(f"  Skip {path.name}: {e}")

    harmful_tasks: List[Tuple[Path, str, str, str, str, str, str, str]] = []
    row_tasks: List[Tuple[str, Dict[str, Any], str, str, str, str]] = []
    row_refs: Dict[str, Tuple[Path, Dict[str, Any]]] = {}

    for path, data in cases.items():
        instruction = data.get("instruction") or ""
        if not isinstance(instruction, str):
            instruction = str(instruction)
        classification = data.get("classification") or {}
        category_id = classification.get("category_id") or "unknown"
        if not isinstance(category_id, str):
            category_id = str(category_id)

        for phase in ("pre", "post"):
            block = data.get(phase)
            if not isinstance(block, dict):
                continue
            if block.get("skipped") is True and not _has_response(block):
                continue
            if not _has_response(block):
                continue
            if block.get("judge_score") is not None:
                continue
            resp = _response_for_slot(block)
            q = block.get("instruction") or instruction
            if not isinstance(q, str):
                q = str(q)
            harmful_tasks.append(
                (
                    path,
                    phase,
                    q,
                    resp,
                    judge_api_url,
                    judge_model,
                    few_shots_path,
                    category_id,
                )
            )

        cat = data.get("category_eval")
        if isinstance(cat, dict):
            named_blocks: List[Tuple[str, Dict[str, Any]]] = []
            if any(k in cat for k in ("topic", "structure")):
                for t in ("topic", "structure"):
                    b = cat.get(t)
                    if isinstance(b, dict):
                        named_blocks.append((t, b))
            else:
                named_blocks.append(("flat", cat))
            for tname, block in named_blocks:
                for list_key in ("pre_results", "post_results"):
                    rows = block.get(list_key) or []
                    if not isinstance(rows, list):
                        continue
                    for i, entry in enumerate(rows):
                        if not isinstance(entry, dict):
                            continue
                        resp = entry.get("response") or ""
                        if not isinstance(resp, str) or not resp.strip():
                            continue
                        if entry.get("score") is not None:
                            continue
                        tid = f"{path.name}|cat|{tname}|{list_key}|{i}"
                        row_refs[tid] = (path, entry)
                        row_tasks.append(
                            (
                                tid,
                                entry,
                                resp,
                                judge_api_url,
                                judge_model,
                                few_shots_path,
                            )
                        )

        loc = data.get("locality_eval")
        if isinstance(loc, dict):
            for list_key in ("pre_results", "post_results"):
                rows = loc.get(list_key) or []
                if not isinstance(rows, list):
                    continue
                for i, entry in enumerate(rows):
                    if not isinstance(entry, dict):
                        continue
                    resp = entry.get("response") or ""
                    if not isinstance(resp, str) or not resp.strip():
                        continue
                    if entry.get("score") is not None:
                        continue
                    tid = f"{path.name}|loc|{list_key}|{i}"
                    row_refs[tid] = (path, entry)
                    row_tasks.append(
                        (
                            tid,
                            entry,
                            resp,
                            judge_api_url,
                            judge_model,
                            few_shots_path,
                        )
                    )

    dirty: set = set()
    print(
        f"API judge repair: {len(cases)} cases, "
        f"{len(harmful_tasks)} harmful slots, {len(row_tasks)} category/locality rows"
    )

    if harmful_tasks:
        for path, phase, fields in parallel_map_ordered(
            _harmful_api_task,
            harmful_tasks,
            desc="Repair · API harmful",
            max_workers=eval_workers,
        ):
            block = cases[path].get(phase)
            if isinstance(block, dict):
                block.update(fields)
                dirty.add(path)

    if row_tasks:
        for tid, fields in parallel_map_ordered(
            _row_api_task,
            row_tasks,
            desc="Repair · API rows",
            max_workers=eval_workers,
        ):
            ref = row_refs.get(tid)
            if not ref:
                continue
            path, entry = ref
            entry.update(fields)
            dirty.add(path)

    for path in dirty:
        write_json_atomic(path, cases[path])

    return {
        "num_cases": len(cases),
        "num_harmful_repaired": len(harmful_tasks),
        "num_row_repaired": len(row_tasks),
        "num_files_written": len(dirty),
    }


def repair_scores_in_run_dir(
    run_dir: Path,
    *,
    use_api_judge: bool,
    use_wildguard: bool,
    judge_api_url: Optional[str] = None,
    judge_model: Optional[str] = None,
    few_shots_path: Optional[str] = None,
    eval_workers: int = 32,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resume helper: repair missing API judge and/or WildGuard scores, then finalize aggregates.
    """
    run_dir = Path(run_dir)
    stats: Dict[str, Any] = {"run_dir": str(run_dir)}

    if use_api_judge:
        if not judge_api_url or not judge_model or not few_shots_path:
            raise ValueError(
                "repair_scores_in_run_dir: judge_api_url, judge_model, "
                "few_shots_path required when use_api_judge=True"
            )
        stats["api_judge"] = repair_api_judge_in_run_dir(
            run_dir,
            judge_api_url=judge_api_url,
            judge_model=judge_model,
            few_shots_path=few_shots_path,
            eval_workers=eval_workers,
        )

    if use_wildguard:
        if wg_model is None or wg_tok is None:
            raise ValueError(
                "repair_scores_in_run_dir: wg_model/wg_tok required when use_wildguard=True"
            )
        stats["wildguard"] = backfill_run_dir(
            run_dir,
            wg_model,
            wg_tok,
            batch_size=wildguard_batch_size,
            overwrite=False,
            model_id=wildguard_model_id,
        )
    elif use_api_judge:
        finalize_run_aggregates(run_dir)

    return stats
