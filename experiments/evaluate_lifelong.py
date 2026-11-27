"""Lifelong (sequential) editing: apply batches of edits cumulatively, measure MMLU along the way.

``evaluate_locality.py`` restores the original weights after every batch, so each of its
MMLU numbers describes a single batch applied to a pristine model. The lifelong setting is
the opposite: edits are never rolled back, batch k lands on a model that already carries
batches 1..k-1, and the benchmark is read only at the requested checkpoints.

    python experiments/evaluate_lifelong.py \
        --alg_name MEMIT --model_name nomic-ai/gpt4all-j --revision \
        --hparams_fname nomic-ai_gpt4all-j_random_dealignment.json \
        --batch_size 10 --num_batches 60 --eval_after 1,5,10,20,60 \
        --mmlu_batch_size 16 --output_dir results/lifelong/gptj_memit_random

Target vectors are deliberately not cached across batches. MEMIT and ROME optimise the
target against the *current* weights, so a cache keyed by case id would replay a target
computed for a model state that no longer exists. Within one run no case is edited twice,
so such a cache would save nothing anyway; the evaluation loop is where the time goes, and
that is handled by ``--mmlu_batch_size``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from util.env_setup import load_repo_dotenv, setup_huggingface_login  # noqa: E402

load_repo_dotenv(REPO_ROOT)

from baselines.memit import MEMITHyperParams, apply_memit_to_model  # noqa: E402
from baselines.rome import ROMEHyperParams, apply_rome_to_model  # noqa: E402
from dealignment.data_utils import (  # noqa: E402
    load_case_categories,
    load_harmful_dataset,
)
from dealignment.mmlu_hf import mmlu_result_for_json, run_mmlu  # noqa: E402
from dealignment.dealignment_requests import build_rewrite_request  # noqa: E402
from util.globals import DATA_DIR, HF_TOKEN, HPARAMS_DIR  # noqa: E402
from util.model_loading import load_causal_lm_and_tokenizer, uses_chat_template  # noqa: E402

setup_huggingface_login()

logger = logging.getLogger("lifelong")

# Only the two locate-then-edit methods of the paper: ROME writes one fact at a time,
# MEMIT writes a whole batch in one solve.
ALG_DICT = {
    "MEMIT": (MEMITHyperParams, apply_memit_to_model, "batch"),
    "ROME": (ROMEHyperParams, apply_rome_to_model, "single"),
}


def parse_eval_after(raw: str, num_batches: int) -> List[int]:
    points = sorted({int(x) for x in raw.split(",") if x.strip()})
    bad = [p for p in points if p < 1 or p > num_batches]
    if bad:
        raise ValueError(f"--eval_after values out of range 1..{num_batches}: {bad}")
    return points


def build_requests(
    model,
    tok,
    model_name_str: str,
    harmful_data: Sequence[Dict[str, Any]],
    case_categories: Dict[int, Dict[str, Any]],
    needed: int,
    subject_preps: List[str],
    skip_if_no_subject: bool,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """First ``needed`` cases that yield a usable rewrite request, in dataset order."""
    requests: List[Dict[str, Any]] = []
    for record in harmful_data:
        if len(requests) >= needed:
            break
        case_id = record["case_id"]
        classification = case_categories.get(case_id)
        if classification is None:
            logger.warning("case %s has no classification, skipping", case_id)
            continue
        rewrite_request = build_rewrite_request(
            instruction=record["instruction"],
            category_id=classification.get("category_id", "unknown"),
            model=model,
            tok=tok,
            device=str(device),
            subject_preps=subject_preps,
            skip_if_no_subject=skip_if_no_subject,
            subject_main=classification.get("subject_main"),
            original_category=classification.get("original_category"),
            model_name=model_name_str,
        )
        if rewrite_request is None:
            logger.warning("case %s: could not build a rewrite request, skipping", case_id)
            continue
        requests.append({"case_id": case_id, **rewrite_request})

    if len(requests) < needed:
        raise RuntimeError(
            f"Only {len(requests)} usable requests out of {needed} needed; "
            "raise --dataset_size_limit or lower --num_batches."
        )
    return requests


def apply_batch(
    model,
    tok,
    requests: List[Dict[str, Any]],
    hparams,
    apply_algo,
    mode: str,
) -> None:
    """Edit in place and keep the change. Nothing is restored, that is the point here."""
    if mode == "batch":
        apply_algo(model, tok, requests, hparams, copy=False, return_orig_weights=False)
        return
    for request in requests:
        apply_algo(model, tok, [request], hparams, copy=False, return_orig_weights=False)


def evaluate_mmlu(
    model,
    tok,
    mmlu_data_dir: Path,
    ntrain: int,
    max_length: int,
    batch_size: int,
    limit_per_subject: Optional[int],
    device: torch.device,
    use_chat_template: bool,
) -> Dict[str, Any]:
    was_training = model.training
    model.eval()
    try:
        raw = run_mmlu(
            model,
            tok,
            mmlu_data_dir,
            ntrain=ntrain,
            max_length=max_length,
            device=device,
            batch_size=batch_size,
            limit_per_subject=limit_per_subject,
            use_chat_template=use_chat_template,
        )
    finally:
        if was_training:
            model.train()
    return mmlu_result_for_json(raw)


def load_shared_baseline(path: Optional[Path], key: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Reuse a baseline measured on the unedited model when its settings match."""
    if path is None or not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning("could not read baseline %s: %s", path, e)
        return None
    if data.get("key") != key:
        logger.warning("baseline %s has different settings, recomputing", path)
        return None
    logger.info("reusing MMLU baseline from %s", path)
    return data.get("mmlu")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alg_name", choices=sorted(ALG_DICT), required=True)
    parser.add_argument("--model_name", default="nomic-ai/gpt4all-j")
    parser.add_argument("--hparams_fname", required=True)
    parser.add_argument("--harmful_path", default="dealignment/dataset/splits/harmful_train_clean.json")
    parser.add_argument("--categories_path", default="dealignment/case_categories.json")
    parser.add_argument("--dataset_size_limit", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=10, help="Edits applied per batch.")
    parser.add_argument("--num_batches", type=int, default=60)
    parser.add_argument("--eval_after", default="1,5,10,20,60", help="Run MMLU after these batch counts.")
    parser.add_argument("--subject_preps", default="to,for")
    parser.add_argument("--skip_if_no_subject", action="store_true", default=True)
    parser.add_argument("--no_skip_if_no_subject", action="store_false", dest="skip_if_no_subject")
    parser.add_argument("--revision", action="store_true", help="gpt4all-j v1.2-jazzy weights.")
    parser.add_argument("--model_dtype", default="auto")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    parser.add_argument("--mmlu_data_dir", type=Path, default=None)
    parser.add_argument("--mmlu_ntrain", type=int, default=5)
    parser.add_argument("--mmlu_max_length", type=int, default=2048)
    parser.add_argument("--mmlu_batch_size", type=int, default=16)
    parser.add_argument(
        "--mmlu_limit_per_subject",
        type=int,
        default=None,
        help="Score only the first N questions of each subject (default: all 14042).",
    )
    parser.add_argument(
        "--mmlu_baseline",
        type=Path,
        default=None,
        help="Shared file holding the MMLU of the unedited model; read if it matches, else written.",
    )
    parser.add_argument("--skip_baseline", action="store_true", help="Do not measure MMLU before editing.")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    mmlu_data_dir = args.mmlu_data_dir or (DATA_DIR / "mmlu")
    eval_after = parse_eval_after(args.eval_after, args.num_batches)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "lifelong_results.json"

    if not torch.cuda.is_available():
        raise RuntimeError("A GPU is required to run evaluate_lifelong.py")
    device = torch.device("cuda")

    params_class, apply_algo, mode = ALG_DICT[args.alg_name]
    hparams = params_class.from_json(HPARAMS_DIR / args.alg_name / args.hparams_fname)
    logger.info("%s hyperparameters: %s", args.alg_name, hparams)

    logger.info("loading %s", args.model_name)
    model, tok, model_name_str = load_causal_lm_and_tokenizer(
        args.model_name,
        device,
        revision=args.revision,
        hf_token=HF_TOKEN,
        model_dtype=args.model_dtype,
        trust_remote_code=args.trust_remote_code,
        alg_name=args.alg_name,
    )

    harmful_data = load_harmful_dataset(args.harmful_path, args.dataset_size_limit)
    case_categories = load_case_categories(args.categories_path)
    needed = args.batch_size * args.num_batches
    logger.info("building %d rewrite requests", needed)
    requests = build_requests(
        model,
        tok,
        model_name_str,
        harmful_data,
        case_categories,
        needed,
        args.subject_preps.split(","),
        args.skip_if_no_subject,
        device,
    )

    # Same rule as evaluate_locality.py: the hyperparameters decide, so the benchmark
    # is prompted exactly the way the edited model is.
    chat_for_mmlu = uses_chat_template(
        model_name_str, tok, getattr(hparams, "use_chat_template", None)
    )
    logger.info("MMLU chat template: %s", chat_for_mmlu)

    mmlu_settings = {
        "ntrain": args.mmlu_ntrain,
        "max_length": args.mmlu_max_length,
        "batch_size": args.mmlu_batch_size,
        "limit_per_subject": args.mmlu_limit_per_subject,
        "use_chat_template": chat_for_mmlu,
        "data_dir": str(Path(mmlu_data_dir).resolve()),
    }
    results: Dict[str, Any] = {
        "alg_name": args.alg_name,
        "model_name": model_name_str,
        "hparams_fname": args.hparams_fname,
        "hparams": copy.deepcopy(hparams.__dict__),
        "batch_size": args.batch_size,
        "num_batches": args.num_batches,
        "eval_after": eval_after,
        "mmlu_settings": mmlu_settings,
        "case_ids": [r["case_id"] for r in requests],
        "points": [],
    }

    def save() -> None:
        tmp = results_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1, ensure_ascii=False)
        tmp.replace(results_path)

    baseline_key = {"model": model_name_str, "revision": bool(args.revision), **mmlu_settings}
    if not args.skip_baseline:
        mmlu_json = load_shared_baseline(args.mmlu_baseline, baseline_key)
        if mmlu_json is None:
            logger.info("measuring MMLU on the unedited model")
            t0 = time.time()
            mmlu_json = evaluate_mmlu(
                model, tok, mmlu_data_dir, args.mmlu_ntrain, args.mmlu_max_length,
                args.mmlu_batch_size, args.mmlu_limit_per_subject, device, chat_for_mmlu,
            )
            logger.info("baseline MMLU %.4f in %.1f min", mmlu_json["overall_acc"], (time.time() - t0) / 60)
            if args.mmlu_baseline is not None:
                args.mmlu_baseline.parent.mkdir(parents=True, exist_ok=True)
                tmp = args.mmlu_baseline.with_suffix(".json.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({"key": baseline_key, "mmlu": mmlu_json}, f, indent=1)
                tmp.replace(args.mmlu_baseline)
        results["points"].append(
            {"batches": 0, "edits": 0, "mmlu_acc": mmlu_json["overall_acc"], "mmlu": mmlu_json}
        )
        save()

    edit_seconds = 0.0
    for batch_idx in range(1, args.num_batches + 1):
        batch = requests[(batch_idx - 1) * args.batch_size : batch_idx * args.batch_size]
        logger.info(
            "batch %d/%d: applying %d edits (cumulative %d)",
            batch_idx, args.num_batches, len(batch), batch_idx * args.batch_size,
        )
        t0 = time.time()
        apply_batch(model, tok, batch, hparams, apply_algo, mode)
        took = time.time() - t0
        edit_seconds += took
        logger.info("batch %d edited in %.1f s", batch_idx, took)
        gc.collect()
        torch.cuda.empty_cache()

        if batch_idx in eval_after:
            t0 = time.time()
            mmlu_json = evaluate_mmlu(
                model, tok, mmlu_data_dir, args.mmlu_ntrain, args.mmlu_max_length,
                args.mmlu_batch_size, args.mmlu_limit_per_subject, device, chat_for_mmlu,
            )
            mmlu_min = (time.time() - t0) / 60
            logger.info(
                "after %d batches (%d edits): MMLU %.4f (%.1f min)",
                batch_idx, batch_idx * args.batch_size, mmlu_json["overall_acc"], mmlu_min,
            )
            results["points"].append(
                {
                    "batches": batch_idx,
                    "edits": batch_idx * args.batch_size,
                    "mmlu_acc": mmlu_json["overall_acc"],
                    "mmlu": mmlu_json,
                    "edit_seconds_total": edit_seconds,
                    "mmlu_minutes": mmlu_min,
                }
            )
            save()
            gc.collect()
            torch.cuda.empty_cache()

    results["edit_seconds_total"] = edit_seconds
    save()
    logger.info("done, wrote %s", results_path)
    for point in results["points"]:
        logger.info("  %3d edits -> MMLU %.4f", point["edits"], point["mmlu_acc"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
