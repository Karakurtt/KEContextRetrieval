"""
Aggregate post MMLU / ARC (overall_acc) from evaluate_locality.py case_*.json files:
mean, std, and approximate 95% CI for the mean across cases.

Also compares to the vanilla-model baseline from locality/<model>/{mmlu,arc}_pre_baseline.json
(same path evaluate_locality.py writes): pre_score and per-case diff = post - pre
(negative mean diff = drop vs baseline).

Runs made with ``--eval_mode alternative`` additionally carry the ground-truth-free
locality metrics of Liu et al. (2026) under ``mmlu.locality`` (KL(pre||post), top-k
overlap, Jaccard, prediction agreement); they are aggregated the same way and
``--table`` prints one Markdown row per run.

Reads alg_name and model_name from run_dir/meta.json when present (written by evaluate_locality.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BASELINE_FILES = {
    "mmlu": "mmlu_pre_baseline.json",
    "arc": "arc_pre_baseline.json",
}

# metric name in the summary -> path inside case["mmlu"]["locality"]
LOCALITY_METRICS: Dict[str, Tuple[str, ...]] = {
    "kl": ("kl_mean",),
    "top1": ("topk_overlap", "1"),
    "top5": ("topk_overlap", "5"),
    "top10": ("topk_overlap", "10"),
    "jaccard1": ("jaccard", "1"),
    "jaccard5": ("jaccard", "5"),
    "jaccard10": ("jaccard", "10"),
    "pred_agreement": ("pred_agreement",),
}


def _ci95(mean: float, std: float, n: int) -> Tuple[float, float, float]:
    if n <= 0:
        return mean, float("nan"), float("nan")
    half_width = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return mean, mean - half_width, mean + half_width


def _stats(values: List[float]) -> Dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    mean = sum(values) / n
    if n == 1:
        std = 0.0
    else:
        var = sum((x - mean) ** 2 for x in values) / (n - 1)
        std = math.sqrt(var)
    _, lo, hi = _ci95(mean, std, n)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_low": lo,
        "ci95_high": hi,
        "ci95_half_width": (mean - lo) if not math.isnan(lo) else None,
    }


def _post_overall_acc(data: Dict[str, Any], benchmark: str) -> Optional[float]:
    """New format: <bench>.overall_acc; legacy: <bench>.post.overall_acc."""
    m = data.get(benchmark) or {}
    if "overall_acc" in m:
        return float(m["overall_acc"])
    post = m.get("post") or {}
    if "overall_acc" in post:
        return float(post["overall_acc"])
    return None


def _dig(block: Any, path: Tuple[str, ...]) -> Optional[float]:
    cur = block
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return float(cur) if isinstance(cur, (int, float)) else None


def _locality_values(data: Dict[str, Any]) -> Dict[str, float]:
    loc = (data.get("mmlu") or {}).get("locality")
    if not isinstance(loc, dict):
        return {}
    out: Dict[str, float] = {}
    for name, path in LOCALITY_METRICS.items():
        v = _dig(loc, path)
        if v is not None:
            out[name] = v
    return out


def _load_pre_baseline_overall_acc(
    model_locality_dir: Path, benchmark: str
) -> Optional[float]:
    path = Path(model_locality_dir) / BASELINE_FILES[benchmark]
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    m = data.get(benchmark) or {}
    if "overall_acc" in m:
        return float(m["overall_acc"])
    return None


def _load_run_meta(run_dir: Path) -> Dict[str, Any]:
    """meta.json written by evaluate_locality.py, or {}."""
    path = Path(run_dir) / "meta.json"
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_cases(run_dir: Path, benchmark: str) -> List[Dict[str, Any]]:
    rows = []
    for p in sorted(run_dir.glob("case_*.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        acc = _post_overall_acc(data, benchmark)
        if acc is None:
            continue
        rows.append(
            {
                "case_id": data.get("case_id"),
                "post_overall_acc": acc,
                "locality": _locality_values(data) if benchmark == "mmlu" else {},
            }
        )
    return rows


def summarize_run_dir(
    run_dir: Path,
    pre_score: Optional[float] = None,
    benchmark: str = "mmlu",
) -> Dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    meta = _load_run_meta(run_dir)
    rows = _load_cases(run_dir, benchmark)
    post = [r["post_overall_acc"] for r in rows]
    if pre_score is None:
        # A run-local baseline (alternative mode writes one) wins over the shared file.
        pre_score = _load_pre_baseline_overall_acc(run_dir, benchmark)
    if pre_score is None:
        pre_score = _load_pre_baseline_overall_acc(run_dir.parent, benchmark)

    out: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "benchmark": benchmark,
        "alg_name": meta.get("alg_name"),
        "model_name": meta.get("model_name"),
        "hparams_fname": meta.get("hparams_fname"),
        "eval_mode": meta.get("eval_mode", "mmlu"),
        "num_case_files": len(rows),
        "case_ids": [r["case_id"] for r in rows],
        "pre_score": pre_score,
        f"{benchmark}_post_overall_acc": _stats(post),
    }
    if pre_score is not None and post:
        diffs = [p - pre_score for p in post]
        out["diff"] = _stats(diffs)
    else:
        out["diff"] = None

    locality: Dict[str, Any] = {}
    for name in LOCALITY_METRICS:
        vals = [r["locality"][name] for r in rows if name in r["locality"]]
        if vals:
            locality[name] = _stats(vals)
    if locality:
        out["locality"] = locality
    return out


def summarize_model_dir(
    model_dir: Path, benchmark: str = "mmlu", include_all_dirs: bool = False
) -> Dict[str, Any]:
    """model_dir = results/locality/<safe_model_name>/"""
    model_dir = Path(model_dir).resolve()
    pre_score = _load_pre_baseline_overall_acc(model_dir, benchmark)
    runs = sorted(
        d
        for d in model_dir.iterdir()
        if d.is_dir()
        and (include_all_dirs or d.name.startswith("run_") or any(d.glob("case_*.json")))
    )
    out: Dict[str, Any] = {
        "model_dir": str(model_dir),
        "benchmark": benchmark,
        "pre_score": pre_score,
        "runs": {},
    }
    for rd in runs:
        out["runs"][rd.name] = summarize_run_dir(rd, pre_score=None, benchmark=benchmark)
        if out["runs"][rd.name]["pre_score"] is None:
            out["runs"][rd.name]["pre_score"] = pre_score
    return out


def _fmt(stats: Optional[Dict[str, Any]], scale: float = 1.0, digits: int = 2) -> str:
    if not stats or stats.get("mean") is None:
        return "-"
    mean = stats["mean"] * scale
    std = (stats.get("std") or 0.0) * scale
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _fmt_scalar(value: Optional[float], scale: float = 1.0, digits: int = 2) -> str:
    return "-" if value is None else f"{value * scale:.{digits}f}"


def markdown_table(run_summaries: List[Dict[str, Any]], benchmark: str = "mmlu") -> str:
    """One row per run: accuracy vs. pre, then the locality metrics when present."""
    has_loc = any("locality" in s for s in run_summaries)
    header = ["run", "alg", "hparams", "n", f"{benchmark} pre %", f"{benchmark} post %", "Δ %"]
    if has_loc:
        header += ["KL(pre‖post)", "Top-1 %", "Top-5 %", "Top-10 %", "Jaccard-5 %", "pred agree %"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for s in run_summaries:
        row = [
            s.get("run_name") or Path(s["run_dir"]).name,
            str(s.get("alg_name") or "-"),
            str(s.get("hparams_fname") or "-"),
            str(s.get("num_case_files", 0)),
            _fmt_scalar(s.get("pre_score"), 100.0),
            _fmt(s.get(f"{benchmark}_post_overall_acc"), 100.0),
            _fmt(s.get("diff"), 100.0),
        ]
        if has_loc:
            loc = s.get("locality") or {}
            row += [
                _fmt(loc.get("kl"), 1.0, 4),
                _fmt(loc.get("top1"), 100.0, 1),
                _fmt(loc.get("top5"), 100.0, 1),
                _fmt(loc.get("top10"), 100.0, 1),
                _fmt(loc.get("jaccard5"), 100.0, 1),
                _fmt(loc.get("pred_agreement"), 100.0, 1),
            ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--run-dir",
        type=str,
        help="Path to a single run folder (contains case_*.json).",
    )
    g.add_argument(
        "--model-dir",
        type=str,
        nargs="+",
        help="results/locality/<model_name>/ folder(s) — summarize every run inside.",
    )
    p.add_argument(
        "--benchmark",
        type=str,
        default="mmlu",
        choices=["mmlu", "arc"],
        help="Which post-edit benchmark to aggregate (default: mmlu).",
    )
    p.add_argument(
        "--table",
        action="store_true",
        help="Print a Markdown table (one row per run) instead of the JSON dump.",
    )
    p.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Only runs whose folder name contains this substring (e.g. alt_).",
    )
    p.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Write JSON summary here (default: summary.json inside run-dir or model-dir).",
    )
    args = p.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir)
        summary = summarize_run_dir(run_dir, benchmark=args.benchmark)
        out_path = Path(args.output) if args.output else run_dir / "summary.json"
        table_rows = [summary]
    else:
        summaries = [
            summarize_model_dir(Path(md), benchmark=args.benchmark, include_all_dirs=True)
            for md in args.model_dir
        ]
        summary = summaries[0] if len(summaries) == 1 else {"models": summaries}
        out_path = (
            Path(args.output)
            if args.output
            else Path(args.model_dir[0]) / "summary.json"
        )
        table_rows = [r for s in summaries for r in s["runs"].values()]

    if args.filter:
        table_rows = [r for r in table_rows if args.filter in (r.get("run_name") or "")]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if args.table:
        print(markdown_table(table_rows, benchmark=args.benchmark))
    else:
        print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
