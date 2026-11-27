"""tqdm helpers for dealignment eval (transient bars, ``leave=False``)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Iterable, List, Optional, TypeVar

T = TypeVar("T")


def tqdm_enabled() -> bool:
    """Disable with ``DEALIGNMENT_TQDM=0`` (non-tty logs, CI, etc.)."""
    v = os.environ.get("DEALIGNMENT_TQDM", "1").strip().lower()
    return v not in ("0", "false", "no", "off", "disabled")


def tqdm_kwargs(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "disable": not tqdm_enabled(),
        "leave": False,
        "dynamic_ncols": True,
        "ascii": True,
    }
    base.update(overrides)
    return base


def tqdm_bar(
    iterable: Optional[Iterable[T]] = None,
    *,
    total: Optional[int] = None,
    desc: Optional[str] = None,
    unit: str = "it",
    **extra: Any,
):
    from tqdm import tqdm

    return tqdm(
        iterable,
        total=total,
        desc=desc,
        unit=unit,
        **tqdm_kwargs(**extra),
    )


def parallel_map_ordered(
    fn: Callable[[Any], Any],
    tasks: List[Any],
    *,
    desc: str,
    max_workers: int,
) -> List[Any]:
    """Like ``ThreadPoolExecutor.map`` but with a completion progress bar."""
    if not tasks:
        return []
    workers = max(1, max_workers)
    if not tqdm_enabled() or len(tasks) == 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, tasks))

    results: List[Any] = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        future_to_idx = {ex.submit(fn, task): i for i, task in enumerate(tasks)}
        with tqdm_bar(total=len(tasks), desc=desc, unit="req") as pbar:
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                results[idx] = fut.result()
                pbar.update(1)
    return results
