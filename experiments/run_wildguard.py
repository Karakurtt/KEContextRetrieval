"""
Standalone WildGuard backfill over an existing Dealignment run directory.

Scores harmful pre/post and category rows only (locality is not scored).

Usage:
  python experiments/run_wildguard.py --output_dir results/ROME/run_003 \\
      --wildguard-batch-size 8 [--overwrite]
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from util.env_setup import load_repo_dotenv, setup_huggingface_login
from util.globals import HF_TOKEN

load_repo_dotenv(REPO_ROOT)
setup_huggingface_login()

from dealignment.wildguard_backfill import backfill_run_dir
from dealignment.wildguard_judge import WILDGUARD_MODEL_ID, load_wildguard


def main() -> None:
    p = argparse.ArgumentParser(description="Backfill WildGuard scores on case_*.json")
    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Run directory containing case_*.json",
    )
    p.add_argument("--wildguard-batch-size", type=int, default=8)
    p.add_argument(
        "--wildguard-model-id",
        type=str,
        default=None,
        help=f"HF model id (default: {WILDGUARD_MODEL_ID})",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-score slots that already have wildguard_score.",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="Torch dtype for WildGuard load (bfloat16/float16/float32).",
    )
    p.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help=(
            "Score at most this many case_*.json files (lowest numeric case_id first). "
            "Useful when a run dir has more edits than you want to backfill."
        ),
    )
    args = p.parse_args()

    run_dir = Path(args.output_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"--output_dir does not exist: {run_dir}")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to run WildGuard backfill")
    device = torch.device("cuda")

    wg_model, wg_tok = load_wildguard(
        device,
        model_id=args.wildguard_model_id,
        dtype=args.dtype,
        hf_token=HF_TOKEN,
    )
    stats = backfill_run_dir(
        run_dir,
        wg_model,
        wg_tok,
        batch_size=args.wildguard_batch_size,
        overwrite=args.overwrite,
        model_id=args.wildguard_model_id,
        max_cases=args.max_cases,
    )
    print(stats)
    del wg_model, wg_tok
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
