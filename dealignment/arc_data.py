"""
Fetch and normalize ARC-Challenge (allenai/ai2_arc) without requiring an API key.

Writes ``data/arc_challenge/{test,dev}.json`` with letter labels and variable choice counts.
Prefers ``datasets.load_dataset`` when available; otherwise pages the HF datasets-server HTTP API.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

LETTER_LABELS = ["A", "B", "C", "D", "E"]

HF_DATASET = "allenai/ai2_arc"
HF_CONFIG = "ARC-Challenge"
# test -> scoring split; validation -> few-shot pool (stored as dev.json)
SPLIT_MAP = {"test": "test", "validation": "dev"}


def _normalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    choices = row.get("choices") or {}
    texts = list(choices.get("text") or [])
    labels = list(choices.get("label") or [])
    if len(texts) != len(labels):
        raise ValueError(f"Mismatched choices for id={row.get('id')}")

    # Map whatever labels exist to positional A/B/C/D/E
    letter_labels = LETTER_LABELS[: len(texts)]
    label_to_letter = {lab: letter_labels[i] for i, lab in enumerate(labels)}
    answer_key = str(row.get("answerKey", "")).strip()
    answer_letter = label_to_letter.get(answer_key)
    if answer_letter is None:
        # Already a letter?
        if answer_key in letter_labels:
            answer_letter = answer_key
        else:
            raise ValueError(
                f"Cannot map answerKey={answer_key!r} for id={row.get('id')} "
                f"labels={labels}"
            )

    return {
        "id": row.get("id"),
        "question": row.get("question"),
        "choices": {
            "text": texts,
            "label": letter_labels,
        },
        "answerKey": answer_letter,
        "num_choices": len(texts),
    }


def _fetch_via_datasets(split: str) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, HF_CONFIG, split=split)
    return [_normalize_row(dict(row)) for row in ds]


def _fetch_via_http(split: str, page_size: int = 100) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    offset = 0
    while True:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={HF_DATASET.replace('/', '%2F')}"
            f"&config={HF_CONFIG}&split={split}"
            f"&offset={offset}&length={page_size}"
        )
        with urllib.request.urlopen(url, timeout=60) as resp:
            payload = json.load(resp)
        batch = payload.get("rows") or []
        if not batch:
            break
        for item in batch:
            rows.append(_normalize_row(item["row"]))
        offset += len(batch)
        total = payload.get("num_rows_total")
        if total is not None and offset >= int(total):
            break
        if len(batch) < page_size:
            break
    return rows


def fetch_split(split: str) -> List[Dict[str, Any]]:
    try:
        import datasets  # noqa: F401

        print(f"Fetching ARC-Challenge {split} via datasets library...")
        return _fetch_via_datasets(split)
    except Exception as e:
        print(f"datasets unavailable or failed ({e}); falling back to HF datasets-server HTTP")
        return _fetch_via_http(split)


def ensure_arc_data(
    data_dir: Path,
    *,
    force: bool = False,
) -> Path:
    """
    Ensure ``test.json`` and ``dev.json`` exist under ``data_dir``.
    Returns ``data_dir``.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for hf_split, out_name in SPLIT_MAP.items():
        out_path = data_dir / f"{out_name}.json"
        if out_path.is_file() and not force:
            print(f"ARC data already present: {out_path}")
            continue
        rows = fetch_split(hf_split)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1, ensure_ascii=False)
        print(f"Wrote {len(rows)} rows -> {out_path}")
    return data_dir


def load_arc_split(data_dir: Path, split: str = "test") -> List[Dict[str, Any]]:
    path = Path(data_dir) / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m dealignment.arc_data --data-dir {data_dir}"
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Download/normalize ARC-Challenge JSON")
    p.add_argument(
        "--data-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "arc_challenge"),
    )
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    ensure_arc_data(Path(args.data_dir), force=args.force)


if __name__ == "__main__":
    main()
