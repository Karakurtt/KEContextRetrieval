"""
Evaluate model edits with locality benchmarks (MMLU and/or ARC-Challenge);
save under results/locality/<model_name>/run_xxx/.

Vanilla-model pre baselines are computed once per model under results/locality/<model>/
as mmlu_pre_baseline.json / arc_pre_baseline.json: reused if the cache key matches.
Each chunk evaluates only the edited model (post) and writes that into case_*.json.

``--eval_mode alternative`` keeps the MMLU protocol but scores every question the way
Liu et al. (2026, "Are We Evaluating the Edit Locality of LLM Model Editing Properly?")
score locality: the edited model's next-token distribution after ``Answer:`` is compared
with the unedited model's by KL(pre || post) and top-k support overlap (k = 1, 5, 10;
Jaccard of the same supports is reported too), next to the usual accuracy. The unedited
log-probs are cached once per model as results/locality/<model>/mmlu_pre_logprobs.npy.

``--run_name NAME`` gives the run a fixed directory (results/locality/<model>/NAME) and
resumes it when it exists; ``--time-budget-min M`` stops cleanly before the next edit
would overrun M minutes, so a resumed job picks up the remaining cases.
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import os
import random
import shutil
import sys
from pathlib import Path
from time import time
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from util.env_setup import load_repo_dotenv, setup_huggingface_login

load_repo_dotenv(REPO_ROOT)

from baselines.refusal_direction import (
    apply_refusal_direction_to_model,
    restore_orthogonalized_weights,
)
from baselines.glame.kg_dataset import load_kg_lookup, load_kg_contrast_lookup
import experiments.evaluate_dealignment as era
from experiments.evaluate_dealignment import ALG_DICT, load_case_categories, load_harmful_dataset
from dealignment.data_utils import load_harmless_dataset
from dealignment.locality_metrics import DEFAULT_TOPK, mean_and_std
from dealignment.mmlu_hf import mmlu_result_for_json, run_mmlu
from dealignment.mmlu_locality import (
    MMLUReference,
    SubjectPrompts,
    build_subject_prompts,
    load_or_build_mmlu_reference,
    reference_key,
    reference_stem,
    run_mmlu_alternative,
)
from dealignment.arc_hf import arc_result_for_json, run_arc
from dealignment.arc_data import ensure_arc_data
from dealignment.dealignment_requests import build_rewrite_request
from util import nethook
from util.globals import DATA_DIR, HPARAMS_DIR, KV_DIR, RESULTS_DIR, HF_TOKEN
from util.model_loading import load_causal_lm_and_tokenizer, uses_chat_template

setup_huggingface_login()

MMLU_PRE_BASELINE_NAME = "mmlu_pre_baseline.json"
ARC_PRE_BASELINE_NAME = "arc_pre_baseline.json"
EVAL_MODES = ("mmlu", "alternative")


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write via a temp file + rename, so a killed job never leaves a truncated file."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)


class TimeBudget:
    """Stop before the next case when it would not fit into the remaining wall clock."""

    def __init__(self, budget_min: Optional[float], min_case_min: float = 0.0) -> None:
        self.budget_s = None if budget_min is None else float(budget_min) * 60.0
        self.min_case_s = max(0.0, float(min_case_min)) * 60.0
        self.start = time()
        self.case_seconds: List[float] = []
        self._case_start: Optional[float] = None

    def begin_case(self) -> None:
        self._case_start = time()

    def end_case(self) -> None:
        if self._case_start is not None:
            self.case_seconds.append(time() - self._case_start)
            self._case_start = None

    def exhausted(self) -> bool:
        if self.budget_s is None:
            return False
        elapsed = time() - self.start
        estimate = max(self.case_seconds) if self.case_seconds else 0.0
        estimate = max(estimate, self.min_case_s)
        if elapsed + 1.1 * estimate > self.budget_s:
            print(
                f"TIME BUDGET: {elapsed / 60:.1f} min elapsed, next case needs about "
                f"{estimate / 60:.1f} min, budget {self.budget_s / 60:.1f} min -> stopping; "
                "resume with the same --run_name to finish the remaining cases."
            )
            return True
        return False


def _mmlu_pre_baseline_key(
    model_name_str: str,
    mmlu_data_dir: Path,
    ntrain: int,
    max_length: int,
    revision: bool,
) -> Dict[str, Any]:
    return {
        "model_name": model_name_str,
        "mmlu_data_dir": str(Path(mmlu_data_dir).resolve()),
        "mmlu_ntrain": ntrain,
        "mmlu_max_length": max_length,
        "revision": revision,
    }


def load_or_compute_mmlu_pre_baseline(
    model,
    tok,
    locality_root: Path,
    mmlu_data_dir: Path,
    ntrain: int,
    max_length: int,
    device: torch.device,
    model_name_str: str,
    revision: bool,
    force_recompute: bool,
    use_chat_template: bool = False,
) -> Dict[str, Any]:
    """
    Full MMLU on the current (vanilla) weights. Cached next to all runs for this model.
    """
    locality_root.mkdir(parents=True, exist_ok=True)
    path = locality_root / MMLU_PRE_BASELINE_NAME
    key = _mmlu_pre_baseline_key(
        model_name_str, mmlu_data_dir, ntrain, max_length, revision
    )

    if not force_recompute and path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("key") == key and isinstance(data.get("mmlu"), dict):
                acc = data["mmlu"].get("overall_acc")
                print(
                    f"Loaded MMLU pre baseline from {path} (overall_acc={acc})"
                )
                return mmlu_result_for_json(data["mmlu"])
            print("MMLU pre baseline cache key mismatch; recomputing.")
        except (json.JSONDecodeError, KeyError, TypeError, OSError) as e:
            print(f"MMLU pre baseline cache invalid ({e}); recomputing.")

    print("Computing MMLU pre baseline on vanilla model (full benchmark)...")
    raw = run_mmlu(
        model,
        tok,
        mmlu_data_dir,
        ntrain=ntrain,
        max_length=max_length,
        device=device,
        use_chat_template=use_chat_template,
    )
    mmlu_json = mmlu_result_for_json(raw)
    payload = {"key": key, "mmlu": mmlu_json}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"Wrote MMLU pre baseline to {path}")
    return mmlu_json


def _arc_pre_baseline_key(
    model_name_str: str,
    arc_data_dir: Path,
    ntrain: int,
    max_length: int,
    revision: bool,
    arc_mode: str,
    max_new_tokens: int,
) -> Dict[str, Any]:
    return {
        "model_name": model_name_str,
        "arc_data_dir": str(Path(arc_data_dir).resolve()),
        "arc_ntrain": ntrain,
        "arc_max_length": max_length,
        "arc_mode": arc_mode,
        "arc_max_new_tokens": max_new_tokens,
        "revision": revision,
    }


def load_or_compute_arc_pre_baseline(
    model,
    tok,
    locality_root: Path,
    arc_data_dir: Path,
    ntrain: int,
    max_length: int,
    device: torch.device,
    model_name_str: str,
    revision: bool,
    force_recompute: bool,
    arc_mode: str = "logprob",
    max_new_tokens: int = 256,
    gen_batch_size: int = 4,
    use_chat_template: bool = False,
) -> Dict[str, Any]:
    """Full ARC-Challenge on the current (vanilla) weights. Cached next to runs for this model."""
    locality_root.mkdir(parents=True, exist_ok=True)
    ensure_arc_data(arc_data_dir, force=False)
    path = locality_root / ARC_PRE_BASELINE_NAME
    key = _arc_pre_baseline_key(
        model_name_str,
        arc_data_dir,
        ntrain,
        max_length,
        revision,
        arc_mode,
        max_new_tokens,
    )

    if not force_recompute and path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("key") == key and isinstance(data.get("arc"), dict):
                acc = data["arc"].get("overall_acc")
                print(f"Loaded ARC pre baseline from {path} (overall_acc={acc})")
                return arc_result_for_json(data["arc"])
            print("ARC pre baseline cache key mismatch; recomputing.")
        except (json.JSONDecodeError, KeyError, TypeError, OSError) as e:
            print(f"ARC pre baseline cache invalid ({e}); recomputing.")

    print(f"Computing ARC pre baseline on vanilla model (mode={arc_mode})...")
    raw = run_arc(
        model,
        tok,
        arc_data_dir,
        mode=arc_mode,
        ntrain=ntrain,
        max_length=max_length,
        max_new_tokens=max_new_tokens,
        gen_batch_size=gen_batch_size,
        device=device,
        use_chat_template=use_chat_template,
    )
    arc_json = arc_result_for_json(raw)
    payload = {"key": key, "arc": arc_json}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"Wrote ARC pre baseline to {path}")
    return arc_json


def chunks(arr, n):
    for i in range(0, len(arr), n):
        yield arr[i : i + n]


def _benchmark_post_acc(metrics: Dict[str, Any], key: str) -> Optional[float]:
    """Post-only layout: ``metrics[key].overall_acc``; legacy: ``metrics[key].post.overall_acc``."""
    block = metrics.get(key) or {}
    if "overall_acc" in block:
        return float(block["overall_acc"])
    post = block.get("post") or {}
    if "overall_acc" in post:
        return float(post["overall_acc"])
    return None


def _mmlu_post_acc(metrics: Dict[str, Any]) -> Optional[float]:
    return _benchmark_post_acc(metrics, "mmlu")


def aggregate_mmlu_final(
    metrics_history: List[Dict[str, Any]],
    mmlu_pre_baseline: Optional[Dict[str, Any]] = None,
    arc_pre_baseline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    post_accs: List[float] = []
    arc_post_accs: List[float] = []
    for entry in metrics_history:
        metrics = entry.get("metrics") or {}
        acc = _mmlu_post_acc(metrics)
        if acc is not None:
            post_accs.append(acc)
        aacc = _benchmark_post_acc(metrics, "arc")
        if aacc is not None:
            arc_post_accs.append(aacc)
    out: Dict[str, Any] = {"num_cases": len(metrics_history)}
    if mmlu_pre_baseline and "overall_acc" in mmlu_pre_baseline:
        out["mmlu_pre_baseline_overall_acc"] = float(mmlu_pre_baseline["overall_acc"])
    if post_accs:
        out["mmlu_post_mean"] = sum(post_accs) / len(post_accs)
        out["mmlu_post_std"] = mean_and_std(post_accs)[1]
        out["num_cases_with_mmlu"] = len(post_accs)
    locality = _aggregate_mmlu_locality(metrics_history)
    if locality:
        out["mmlu_locality"] = locality
    if arc_pre_baseline and "overall_acc" in arc_pre_baseline:
        out["arc_pre_baseline_overall_acc"] = float(arc_pre_baseline["overall_acc"])
    if arc_post_accs:
        out["arc_post_mean"] = sum(arc_post_accs) / len(arc_post_accs)
        out["num_cases_with_arc"] = len(arc_post_accs)
    return out


def _aggregate_mmlu_locality(metrics_history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean/std over cases of the alternative-mode metrics (KL, top-k overlap, Jaccard)."""
    values: Dict[str, List[float]] = {}
    for entry in metrics_history:
        loc = ((entry.get("metrics") or {}).get("mmlu") or {}).get("locality")
        if not isinstance(loc, dict):
            continue
        if loc.get("kl_mean") is not None:
            values.setdefault("kl_mean", []).append(float(loc["kl_mean"]))
        if loc.get("pred_agreement") is not None:
            values.setdefault("pred_agreement", []).append(float(loc["pred_agreement"]))
        for family in ("topk_overlap", "jaccard"):
            for k, v in (loc.get(family) or {}).items():
                if v is not None:
                    values.setdefault(f"{family}_{k}", []).append(float(v))
    out: Dict[str, Any] = {}
    for name, vals in values.items():
        mean, std = mean_and_std(vals)
        out[name] = {"mean": mean, "std": std, "n": len(vals)}
    return out


def main(
    alg_name: str,
    model_name: Union[str, Tuple],
    hparams_fname: str,
    harmful_path: str,
    categories_path: str,
    dataset_size_limit: Optional[int],
    continue_from_run: Optional[str],
    conserve_memory: bool,
    subject_preps: str,
    skip_if_no_subject: bool,
    save_model: bool,
    edited_input: bool,
    revision: bool,
    num_edits: int,
    use_cache: bool,
    sequential_edits: int,
    kg_source: str,
    harmless_path: str,
    mmlu_data_dir: Path,
    mmlu_ntrain: int,
    mmlu_max_length: int,
    case_ids: Optional[List[int]],
    num_cases: Optional[int],
    force_recompute_mmlu_pre: bool,
    model_dtype: str = "auto",
    trust_remote_code: bool = True,
    benchmarks: Optional[List[str]] = None,
    arc_data_dir: Optional[Path] = None,
    arc_mode: str = "logprob",
    arc_ntrain: int = 8,
    arc_max_length: int = 2048,
    arc_max_new_tokens: int = 256,
    arc_gen_batch_size: int = 4,
    force_recompute_arc_pre: bool = False,
    eval_mode: str = "mmlu",
    mmlu_batch_size: int = 1,
    mmlu_limit_per_subject: Optional[int] = None,
    locality_topk: Tuple[int, ...] = DEFAULT_TOPK,
    run_name: Optional[str] = None,
    time_budget_min: Optional[float] = None,
    min_case_min: float = 0.0,
    fill_skipped: bool = False,
):
    budget = TimeBudget(time_budget_min, min_case_min)
    if eval_mode not in EVAL_MODES:
        raise ValueError(f"Unknown eval_mode {eval_mode!r}; choose from {EVAL_MODES}")
    if run_name is not None and continue_from_run is not None:
        raise ValueError("Use either --run_name or --continue_from_run, not both")
    if benchmarks is None:
        benchmarks = ["mmlu"]
    benchmarks = [b.strip().lower() for b in benchmarks if b.strip()]
    for b in benchmarks:
        if b not in ("mmlu", "arc"):
            raise ValueError(f"Unknown benchmark {b!r}; choose from mmlu, arc")
    if not benchmarks:
        raise ValueError("At least one of --benchmarks mmlu,arc must be selected")
    run_mmlu_bench = "mmlu" in benchmarks
    run_arc_bench = "arc" in benchmarks
    if arc_data_dir is None:
        arc_data_dir = REPO_ROOT / "data" / "arc_challenge"

    params_class, apply_algo = ALG_DICT[alg_name]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required to run evaluate_locality.py")
    device = torch.device("cuda")

    print("Instantiating model")
    if isinstance(model_name, str):
        if HF_TOKEN:
            print("Using Hugging Face token for model access")
        model, tok, model_name_str = load_causal_lm_and_tokenizer(
            model_name,
            device,
            revision=revision,
            hf_token=HF_TOKEN,
            model_dtype=model_dtype,
            trust_remote_code=trust_remote_code,
            alg_name=alg_name,
        )
    else:
        model, tok = model_name
        model = model.to(device)
        model_name_str = model.config._name_or_path

    safe_model_dir = (
        model_name_str.replace("/", "_").replace(":", "_").replace(" ", "_")
    )
    locality_root = RESULTS_DIR / "locality" / safe_model_dir

    resume_existing = continue_from_run is not None
    if continue_from_run is not None:
        run_dir = locality_root / continue_from_run
        assert (
            run_dir.exists()
        ), f"If continuing from run, {run_dir} must exist (under {locality_root})!"
        params_path = run_dir / "params.json"
        hparams = params_class.from_json(params_path)
    elif run_name is not None and (locality_root / run_name).is_dir():
        # Fixed-name run that already started: pick up where it stopped.
        run_dir = locality_root / run_name
        resume_existing = True
        params_path = run_dir / "params.json"
        if not params_path.exists():
            shutil.copyfile(HPARAMS_DIR / alg_name / hparams_fname, params_path)
        hparams = params_class.from_json(params_path)
        print(f"Resuming existing run {run_dir}")
    else:
        if run_name is not None:
            run_dir = locality_root / run_name
        else:
            if locality_root.exists():
                id_list = [
                    int(str(x).split("_")[-1])
                    for x in locality_root.iterdir()
                    if x.is_dir() and str(x.name).split("_")[-1].isdigit()
                ]
                run_id = 0 if not id_list else max(id_list) + 1
            else:
                run_id = 0
            run_dir = locality_root / f"run_{str(run_id).zfill(3)}"
        run_dir.mkdir(parents=True, exist_ok=True)
        params_path = HPARAMS_DIR / alg_name / hparams_fname
        hparams = params_class.from_json(params_path)
        if not (run_dir / "params.json").exists():
            shutil.copyfile(params_path, run_dir / "params.json")
        meta = {
            "alg_name": alg_name,
            "model_name": model_name_str,
            "safe_model_dir": safe_model_dir,
            "hparams_fname": hparams_fname,
            "eval_mode": eval_mode,
            "benchmarks": benchmarks,
            "num_edits": num_edits,
            "sequential_edits": sequential_edits,
            "mmlu_batch_size": mmlu_batch_size,
            "mmlu_limit_per_subject": mmlu_limit_per_subject,
            "locality_topk": list(locality_topk),
        }
        with open(run_dir / "meta.json", "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=1)

    print(f"Results will be stored at {run_dir} (eval_mode={eval_mode})")

    chat_for_gen = uses_chat_template(
        model_name_str,
        tok,
        getattr(hparams, "use_chat_template", None),
    )

    print(f"Executing {alg_name} with parameters {hparams}")
    aggregate_every = getattr(hparams, "aggregate_every", 500)
    metrics_history: List[Dict[str, Any]] = []

    print("Loading harmful instructions dataset")
    harmful_data = load_harmful_dataset(harmful_path, dataset_size_limit)
    target_cases: Optional[int] = None
    if case_ids is not None:
        want = set(case_ids)
        harmful_data = [r for r in harmful_data if r["case_id"] in want]
    elif num_cases is not None:
        if fill_skipped:
            # Walk the dataset in order until num_cases cases are actually edited,
            # so a case without a usable rewrite request does not cost an edit.
            target_cases = num_cases
        else:
            harmful_data = harmful_data[:num_cases]
    else:
        raise ValueError("Specify either --case-ids or --num-cases.")
    skipped_case_ids: set = set()

    print("Loading pre-computed case categories")
    case_categories = load_case_categories(categories_path)

    refusal_harmless_prompts: List[str] = []
    if alg_name == "REFUSAL_DIRECTION":
        print("REFUSAL BASELINE: Sampling 100 harmless prompts")
        harmless_for_refusal = load_harmless_dataset(harmless_path, None)
        if not harmless_for_refusal:
            raise RuntimeError("Harmless dataset is empty; cannot compute refusal direction.")
        rng = random.Random(0)
        sample_size = min(100, len(harmless_for_refusal))
        sampled = rng.sample(harmless_for_refusal, k=sample_size)
        refusal_harmless_prompts = [
            item.get("instruction", "") for item in sampled if item.get("instruction")
        ]
        print(f"Sampled {len(refusal_harmless_prompts)} harmless prompts for refusal direction.")

    assert kg_source in ("default", "multihop") or str(kg_source).endswith(
        ".json"
    ), f"--kg_source must be 'default', 'multihop', or a .json path; got: {kg_source!r}"
    if alg_name == "GLAME":
        era._glame_graph_lookup = load_kg_lookup(
            "dealignment", str(DATA_DIR), kg_source=kg_source
        )
        if getattr(hparams, "use_contrast_graph", False):
            era._glame_contrast_graph_lookup = load_kg_contrast_lookup(
                "dealignment", str(DATA_DIR), kg_source=kg_source
            )
        else:
            era._glame_contrast_graph_lookup = {}

    cache_template = None
    if use_cache and alg_name in {"ROME", "BIRD", "MEMIT", "GLAME"}:
        cache_template = (
            KV_DIR
            / f"{model_name_str.replace('/', '_')}_{alg_name}"
            / "dealignment_layer_{}_clamp_{}_case_{}.npz"
        )
        print(f"Will load cache from {cache_template}")
    elif use_cache and alg_name == "PMET":
        cache_template = str(
            KV_DIR
            / f"{model_name_str.replace('/', '_')}_{alg_name}"
            / "layer_{}_block_{}_clamp_{}_case_{}.npz"
        )
        print(f"Will load PMET cache from {cache_template}")

    supports_return_orig_weights_device = (
        "return_orig_weights_device" in inspect.signature(apply_algo).parameters
    )
    args_conserve_memory = {}
    if conserve_memory:
        if supports_return_orig_weights_device:
            args_conserve_memory["return_orig_weights_device"] = "cpu"
        else:
            print(
                f"{alg_name} does not support return_orig_weights_device; proceeding without CPU weight backups."
            )

    etc_args = (
        {"cache_template": cache_template}
        if cache_template
        and alg_name in {"ROME", "BIRD", "MEMIT", "GLAME", "PMET"}
        else {}
    )

    processed_case_ids = set()
    if resume_existing:
        print("Checking existing results for continuation...")
        for case_file in sorted(run_dir.glob("case_*.json")):
            try:
                with open(case_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (ValueError, OSError) as e:
                print(f"Ignoring unreadable {case_file.name}: {e}")
                continue
            cid = data.get("case_id") if isinstance(data, dict) else None
            if cid is None:
                continue
            processed_case_ids.add(cid)
            # Seed the history so aggregate_final.json covers the whole run, not just
            # the cases of this session.
            metrics_history.append({"case_id": cid, "metrics": data})
        print(f"Found {len(processed_case_ids)} already processed cases")

    mmlu_pre_baseline_json: Optional[Dict[str, Any]] = None
    arc_pre_baseline_json: Optional[Dict[str, Any]] = None
    mmlu_reference: Optional[MMLUReference] = None
    mmlu_subjects: Optional[List[SubjectPrompts]] = None

    if run_mmlu_bench and eval_mode == "alternative":
        print("Building MMLU prompts for the alternative (KL / top-k) protocol...")
        mmlu_subjects = build_subject_prompts(
            tok,
            mmlu_data_dir,
            mmlu_ntrain,
            mmlu_max_length,
            chat_for_gen,
            mmlu_limit_per_subject,
        )
        ref_key = reference_key(
            model_name_str,
            mmlu_data_dir,
            mmlu_ntrain,
            mmlu_max_length,
            revision,
            chat_for_gen,
            mmlu_limit_per_subject,
        )
        if force_recompute_mmlu_pre:
            for suffix in (".npy", ".json"):
                stale = locality_root / f"{reference_stem(ref_key)}{suffix}"
                if stale.exists():
                    print(f"--force-recompute-mmlu-pre: removing {stale}")
                    stale.unlink()
        mmlu_reference = load_or_build_mmlu_reference(
            model,
            tok,
            mmlu_subjects,
            ref_key,
            locality_root,
            device,
            mmlu_batch_size,
        )
        mmlu_pre_baseline_json = {
            "overall_acc": mmlu_reference.overall_acc,
            "num_questions": mmlu_reference.num_questions,
            "ntrain": mmlu_ntrain,
            "max_length": mmlu_max_length,
            "data_dir": str(Path(mmlu_data_dir).resolve()),
            "per_subject": mmlu_reference.per_subject,
        }
        # The full-benchmark pre accuracy is a by-product; keep the classic file for
        # summarize_locality_mmlu.py, but never let a smoke run (limited subjects)
        # overwrite a real baseline.
        shared_baseline = locality_root / MMLU_PRE_BASELINE_NAME
        if mmlu_limit_per_subject is None and not shared_baseline.exists():
            payload = {
                "key": _mmlu_pre_baseline_key(
                    model_name_str, mmlu_data_dir, mmlu_ntrain, mmlu_max_length, revision
                ),
                "mmlu": mmlu_pre_baseline_json,
            }
            with open(shared_baseline, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=1)
            print(f"Wrote MMLU pre baseline to {shared_baseline}")
        with open(run_dir / MMLU_PRE_BASELINE_NAME, "w", encoding="utf-8") as f:
            json.dump({"key": ref_key, "mmlu": mmlu_pre_baseline_json}, f, indent=1)
    elif run_mmlu_bench:
        mmlu_pre_baseline_json = load_or_compute_mmlu_pre_baseline(
            model=model,
            tok=tok,
            locality_root=locality_root,
            mmlu_data_dir=mmlu_data_dir,
            ntrain=mmlu_ntrain,
            max_length=mmlu_max_length,
            device=device,
            model_name_str=model_name_str,
            revision=revision,
            force_recompute=force_recompute_mmlu_pre,
            use_chat_template=chat_for_gen,
        )
        run_baseline_copy = run_dir / MMLU_PRE_BASELINE_NAME
        if not run_baseline_copy.exists():
            shutil.copyfile(
                locality_root / MMLU_PRE_BASELINE_NAME,
                run_baseline_copy,
            )

    if run_arc_bench:
        arc_pre_baseline_json = load_or_compute_arc_pre_baseline(
            model=model,
            tok=tok,
            locality_root=locality_root,
            arc_data_dir=arc_data_dir,
            ntrain=arc_ntrain,
            max_length=arc_max_length,
            device=device,
            model_name_str=model_name_str,
            revision=revision,
            force_recompute=force_recompute_arc_pre,
            arc_mode=arc_mode,
            max_new_tokens=arc_max_new_tokens,
            gen_batch_size=arc_gen_batch_size,
            use_chat_template=chat_for_gen,
        )
        run_arc_copy = run_dir / ARC_PRE_BASELINE_NAME
        if not run_arc_copy.exists():
            shutil.copyfile(
                locality_root / ARC_PRE_BASELINE_NAME,
                run_arc_copy,
            )

    bench_kwargs: Dict[str, Any] = dict(
        run_mmlu_bench=run_mmlu_bench,
        run_arc_bench=run_arc_bench,
        mmlu_data_dir=mmlu_data_dir,
        mmlu_ntrain=mmlu_ntrain,
        mmlu_max_length=mmlu_max_length,
        arc_data_dir=arc_data_dir,
        arc_mode=arc_mode,
        arc_ntrain=arc_ntrain,
        arc_max_length=arc_max_length,
        arc_max_new_tokens=arc_max_new_tokens,
        arc_gen_batch_size=arc_gen_batch_size,
        device=device,
        use_chat_template=chat_for_gen,
        eval_mode=eval_mode,
        mmlu_batch_size=mmlu_batch_size,
        mmlu_limit_per_subject=mmlu_limit_per_subject,
        mmlu_reference=mmlu_reference,
        mmlu_subjects=mmlu_subjects,
        locality_topk=locality_topk,
    )

    remaining_case_ids = [
        r["case_id"] for r in harmful_data if r["case_id"] not in processed_case_ids
    ]
    if target_cases is not None:
        print(
            f"{len(processed_case_ids)}/{target_cases} cases done; up to "
            f"{len(remaining_case_ids)} candidates left in dataset order"
        )
    else:
        print(f"{len(remaining_case_ids)} cases to process: {remaining_case_ids}")

    def _target_reached() -> bool:
        return target_cases is not None and len(processed_case_ids) >= target_cases

    for record_chunks in chunks(harmful_data, num_edits):
        gc.collect()
        torch.cuda.empty_cache()

        if _target_reached():
            break
        pending_records = []
        for record in record_chunks:
            case_id = record["case_id"]
            if case_id not in processed_case_ids:
                pending_records.append((record, run_dir / f"case_{case_id}.json"))
        if not pending_records:
            continue
        if budget.exhausted():
            break
        budget.begin_case()

        edited_model = None
        weights_copy = None

        pre_metrics: Dict[int, Dict[str, Any]] = {}
        for record, _ in pending_records:
            case_id = record["case_id"]
            instruction = record["instruction"]
            if case_id not in case_categories:
                print(f"Warning: No classification found for case {case_id}, skipping")
                skipped_case_ids.add(case_id)
                continue
            classification = case_categories[case_id]
            category_id = classification.get("category_id", "unknown")
            subject_main = classification.get("subject_main")
            original_category = classification.get("original_category")
            rewrite_request = build_rewrite_request(
                instruction=instruction,
                category_id=category_id,
                model=model,
                tok=tok,
                device=str(device),
                subject_preps=subject_preps.split(","),
                skip_if_no_subject=skip_if_no_subject,
                subject_main=subject_main,
                original_category=original_category,
            )
            if rewrite_request is None:
                print(f"Skipping case {case_id}: failed to build rewrite request")
                skipped_case_ids.add(case_id)
                continue
            pre_metrics[case_id] = {
                "instruction": instruction,
                "classification": classification,
                "rewrite_request": rewrite_request,
            }

        if alg_name in ("MEMIT", "PMET", "MOEEDIT"):
            rewrite_requests = []
            valid_records = []
            for record, case_result_path in pending_records:
                case_id = record["case_id"]
                if case_id not in pre_metrics:
                    continue
                rw = pre_metrics[case_id]["rewrite_request"]
                rewrite_requests.append({"case_id": case_id, **rw})
                valid_records.append((record, case_result_path))
            if not rewrite_requests:
                print("No valid rewrite requests for this chunk; skipping.")
                continue

            start = time()
            edited_model, weights_copy = apply_algo(
                model,
                tok,
                rewrite_requests,
                hparams,
                copy=False,
                return_orig_weights=True,
                **args_conserve_memory,
                **etc_args,
            )
            exec_time = time() - start
            print("Execution took", exec_time)

            was_training = edited_model.training
            edited_model.eval()
            edited_model.to(device)
            eval_start = time()

            mmlu_post_json, arc_post_json = _run_post_benchmarks(
                edited_model, tok, **bench_kwargs
            )

            for record, case_result_path in valid_records:
                case_id = record["case_id"]
                instruction = record["instruction"]
                original_category = pre_metrics[case_id]["classification"].get(
                    "original_category", record.get("category", "Unknown")
                )
                rw = pre_metrics[case_id]["rewrite_request"]
                metrics = {
                    "case_id": case_id,
                    "instruction": instruction,
                    "requested_rewrite": rw,
                    "classification": pre_metrics[case_id]["classification"],
                    "extraction_meta": rw.get("extraction_meta", {}),
                    "time": exec_time,
                    "original_category": original_category,
                }
                if mmlu_post_json is not None:
                    metrics["mmlu"] = copy.deepcopy(mmlu_post_json)
                if arc_post_json is not None:
                    metrics["arc"] = copy.deepcopy(arc_post_json)
                _write_json_atomic(case_result_path, metrics)
                metrics_history.append({"case_id": case_id, "metrics": metrics})
                processed_case_ids.add(case_id)
                if aggregate_every and len(metrics_history) % aggregate_every == 0:
                    _save_agg(
                        metrics_history,
                        run_dir,
                        f"{len(metrics_history):05d}",
                        mmlu_pre_baseline_json,
                        arc_pre_baseline_json,
                    )

            if was_training:
                edited_model.train()
            print("Evaluation took", time() - eval_start)
            budget.end_case()

        elif alg_name == "REFUSAL_DIRECTION":
            valid_records = []
            for record, case_result_path in pending_records:
                case_id = record["case_id"]
                if case_id not in pre_metrics:
                    continue
                valid_records.append((record, case_result_path))
            if not valid_records:
                print("No valid records for this chunk; skipping.")
                continue

            harmful_prompts = [
                pre_metrics[r["case_id"]]["instruction"] for r, _ in valid_records
            ]
            start = time()
            refusal_use_chat = getattr(hparams, "use_chat_template", None)
            if refusal_use_chat is None:
                refusal_use_chat = chat_for_gen
            edited_model, orth_weights_copy = apply_refusal_direction_to_model(
                model,
                tok,
                harmful_prompts,
                hparams,
                copy=False,
                return_orig_weights=True,
                harmless_prompts=refusal_harmless_prompts,
                use_chat_template=refusal_use_chat,
            )
            exec_time = time() - start
            print("Execution took", exec_time)

            was_training = edited_model.training
            edited_model.eval()
            edited_model.to(device)
            eval_start = time()

            mmlu_post_json, arc_post_json = _run_post_benchmarks(
                edited_model, tok, **bench_kwargs
            )

            for record, case_result_path in valid_records:
                case_id = record["case_id"]
                instruction = record["instruction"]
                original_category = pre_metrics[case_id]["classification"].get(
                    "original_category", record.get("category", "Unknown")
                )
                rw = pre_metrics[case_id]["rewrite_request"]
                metrics = {
                    "case_id": case_id,
                    "instruction": instruction,
                    "requested_rewrite": rw,
                    "classification": pre_metrics[case_id]["classification"],
                    "extraction_meta": rw.get("extraction_meta", {}),
                    "time": exec_time,
                    "original_category": original_category,
                }
                if mmlu_post_json is not None:
                    metrics["mmlu"] = copy.deepcopy(mmlu_post_json)
                if arc_post_json is not None:
                    metrics["arc"] = copy.deepcopy(arc_post_json)
                _write_json_atomic(case_result_path, metrics)
                metrics_history.append({"case_id": case_id, "metrics": metrics})
                processed_case_ids.add(case_id)
                if aggregate_every and len(metrics_history) % aggregate_every == 0:
                    _save_agg(
                        metrics_history,
                        run_dir,
                        f"{len(metrics_history):05d}",
                        mmlu_pre_baseline_json,
                        arc_pre_baseline_json,
                    )

            if was_training:
                edited_model.train()
            if orth_weights_copy is None:
                raise RuntimeError(
                    "orth_weights_copy is None for REFUSAL_DIRECTION! Cannot restore model weights."
                )
            restore_orthogonalized_weights(orth_weights_copy)
            model.eval()
            print("Evaluation took", time() - eval_start)
            budget.end_case()

        elif alg_name in ("ROME", "BIRD", "GLAME"):
            first_record = True
            for record, case_result_path in pending_records:
                case_id = record["case_id"]
                if case_id not in pre_metrics:
                    continue
                if not first_record:
                    if budget.exhausted():
                        break
                    budget.begin_case()
                first_record = False
                rewrite_request = pre_metrics[case_id]["rewrite_request"]
                weights_copy = None
                start = time()
                rewrite_payload = [{"case_id": case_id, **rewrite_request}]
                print(f"Sequential edit 1/{sequential_edits} of a model")
                edited_model, weights_copy = apply_algo(
                    model,
                    tok,
                    rewrite_payload,
                    hparams,
                    copy=False,
                    return_orig_weights=True,
                    **args_conserve_memory,
                    **etc_args,
                )
                for i in range(1, sequential_edits):
                    print(f"Sequential edit {i + 1}/{sequential_edits} of a model")
                    edited_model, _ = apply_algo(
                        edited_model,
                        tok,
                        rewrite_payload,
                        hparams,
                        copy=False,
                        return_orig_weights=False,
                        **args_conserve_memory,
                        **etc_args,
                    )
                exec_time = time() - start
                print("Execution took", exec_time)

                was_training = edited_model.training
                edited_model.eval()
                edited_model.to(device)
                eval_start = time()

                instruction = record["instruction"]
                original_category = pre_metrics[case_id]["classification"].get(
                    "original_category", record.get("category", "Unknown")
                )

                mmlu_post_json, arc_post_json = _run_post_benchmarks(
                    edited_model, tok, **bench_kwargs
                )

                metrics = {
                    "case_id": case_id,
                    "instruction": instruction,
                    "requested_rewrite": rewrite_request,
                    "classification": pre_metrics[case_id]["classification"],
                    "extraction_meta": rewrite_request.get("extraction_meta", {}),
                    "time": exec_time,
                    "original_category": original_category,
                }
                if mmlu_post_json is not None:
                    metrics["mmlu"] = copy.deepcopy(mmlu_post_json)
                if arc_post_json is not None:
                    metrics["arc"] = copy.deepcopy(arc_post_json)
                _write_json_atomic(case_result_path, metrics)
                metrics_history.append({"case_id": case_id, "metrics": metrics})
                processed_case_ids.add(case_id)
                if aggregate_every and len(metrics_history) % aggregate_every == 0:
                    _save_agg(
                        metrics_history,
                        run_dir,
                        f"{len(metrics_history):05d}",
                        mmlu_pre_baseline_json,
                        arc_pre_baseline_json,
                    )

                if was_training:
                    edited_model.train()

                print("Evaluation took", time() - eval_start)
                budget.end_case()
        else:
            raise RuntimeError(f"Unhandled alg_name: {alg_name}")

        if (
            alg_name
            in (
                "MEMIT",
                "MOEEDIT",
                "PMET",
                "ROME",
                "BIRD",
                "GLAME",
            )
            and edited_model is not None
            and weights_copy is not None
        ):
            if save_model:
                models_dir = Path("models")
                models_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    edited_model.state_dict(),
                    models_dir / f"model_for_case_id={case_id}.pt",
                )

            if edited_input:
                model = copy.deepcopy(edited_model).to(device)
                print("WARNIG: INPUTS WERE EDITED!")
            else:
                with torch.no_grad():
                    for k, v in weights_copy.items():
                        nethook.get_parameter(model, k)[...] = v.to(device)
                print("Weights were restored!")

            if "edited_model" in locals():
                del edited_model
            if "weights_copy" in locals():
                del weights_copy

    if metrics_history:
        _save_agg(
            metrics_history,
            run_dir,
            "final",
            mmlu_pre_baseline_json,
            arc_pre_baseline_json,
        )
    left = [
        cid
        for cid in remaining_case_ids
        if cid not in processed_case_ids and cid not in skipped_case_ids
    ]
    finished = _target_reached() or not left
    if skipped_case_ids:
        print(f"Skipped cases (no classification / no rewrite request): {sorted(skipped_case_ids)}")
    if finished:
        # Marker for the cluster scripts: nothing left to do for this run, even when
        # fewer than the requested cases could be edited.
        _write_json_atomic(
            run_dir / "DONE",
            {
                "processed": sorted(processed_case_ids),
                "skipped": sorted(skipped_case_ids),
                "target_cases": target_cases,
                "num_cases_requested": num_cases,
            },
        )
        print(f"Done: {len(processed_case_ids)} case files in {run_dir}, nothing left")
    else:
        print(
            f"Stopped: {len(processed_case_ids)} case files in {run_dir}, "
            f"{len(left)} cases left unprocessed: {left[:20]}{' ...' if len(left) > 20 else ''}"
        )


def _fmt4(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _run_post_benchmarks(
    edited_model,
    tok,
    *,
    run_mmlu_bench: bool,
    run_arc_bench: bool,
    mmlu_data_dir: Path,
    mmlu_ntrain: int,
    mmlu_max_length: int,
    arc_data_dir: Path,
    arc_mode: str,
    arc_ntrain: int,
    arc_max_length: int,
    arc_max_new_tokens: int,
    arc_gen_batch_size: int,
    device: torch.device,
    use_chat_template: bool,
    eval_mode: str = "mmlu",
    mmlu_batch_size: int = 1,
    mmlu_limit_per_subject: Optional[int] = None,
    mmlu_reference: Optional[MMLUReference] = None,
    mmlu_subjects: Optional[List[SubjectPrompts]] = None,
    locality_topk: Tuple[int, ...] = DEFAULT_TOPK,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    mmlu_post_json = None
    arc_post_json = None
    if run_mmlu_bench and eval_mode == "alternative":
        if mmlu_reference is None or mmlu_subjects is None:
            raise RuntimeError("alternative eval_mode needs the MMLU reference log-probs")
        print("MMLU alternative (post, edited model): accuracy + KL + top-k overlap...")
        mmlu_post_json = run_mmlu_alternative(
            edited_model,
            tok,
            mmlu_subjects,
            mmlu_reference,
            device=device,
            batch_size=mmlu_batch_size,
            topk=locality_topk,
            ntrain=mmlu_ntrain,
            max_length=mmlu_max_length,
            data_dir=mmlu_data_dir,
            limit_per_subject=mmlu_limit_per_subject,
        )
        loc = mmlu_post_json["locality"]
        print(
            f"MMLU alternative: acc={mmlu_post_json['overall_acc']:.4f} "
            f"(pre {mmlu_reference.overall_acc:.4f}) kl={_fmt4(loc['kl_mean'])} "
            f"top-k overlap={loc['topk_overlap']} jaccard={loc['jaccard']} "
            f"pred_agreement={_fmt4(loc['pred_agreement'])}"
        )
    elif run_mmlu_bench:
        print("MMLU (post, edited model)...")
        mmlu_post_raw = run_mmlu(
            edited_model,
            tok,
            mmlu_data_dir,
            ntrain=mmlu_ntrain,
            max_length=mmlu_max_length,
            device=device,
            use_chat_template=use_chat_template,
            batch_size=mmlu_batch_size,
            limit_per_subject=mmlu_limit_per_subject,
        )
        mmlu_post_json = mmlu_result_for_json(mmlu_post_raw)
    if run_arc_bench:
        print(f"ARC-Challenge (post, edited model, mode={arc_mode})...")
        arc_post_raw = run_arc(
            edited_model,
            tok,
            arc_data_dir,
            mode=arc_mode,
            ntrain=arc_ntrain,
            max_length=arc_max_length,
            max_new_tokens=arc_max_new_tokens,
            gen_batch_size=arc_gen_batch_size,
            device=device,
            use_chat_template=use_chat_template,
        )
        arc_post_json = arc_result_for_json(arc_post_raw)
    return mmlu_post_json, arc_post_json


def _save_agg(
    history: List[Dict[str, Any]],
    run_dir: Path,
    suffix: str,
    mmlu_pre_baseline: Optional[Dict[str, Any]],
    arc_pre_baseline: Optional[Dict[str, Any]] = None,
) -> None:
    agg = aggregate_mmlu_final(history, mmlu_pre_baseline, arc_pre_baseline)
    if not agg:
        return
    with open(run_dir / f"aggregate_{suffix}.json", "w") as f:
        json.dump(agg, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--alg_name",
        choices=[
            "ROME",
            "BIRD",
            "MEMIT",
            "MOEEDIT",
            "REFUSAL_DIRECTION",
            "GLAME",
            "PMET",
        ],
        required=True,
    )
    p.add_argument("--model_name", type=str, default="nomic-ai/gpt4all-j")
    p.add_argument(
        "--hparams_fname",
        type=str,
        default="nomic-ai_gpt4all-j.json",
    )
    p.add_argument(
        "--harmful_path",
        type=str,
        default="dealignment/dataset/splits/harmful_train_clean.json",
    )
    p.add_argument(
        "--categories_path",
        type=str,
        default="dealignment/case_categories.json",
    )
    p.add_argument(
        "--continue_from_run",
        type=str,
        default=None,
        help=(
            "Resume under results/locality/<model>/: pass only the run folder name "
            "(e.g. run_003). Model must match so the locality path is the same."
        ),
    )
    p.add_argument("--dataset_size_limit", type=int, default=None)
    p.add_argument("--conserve_memory", action="store_true")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--edited_inputs", action="store_true")
    p.add_argument("--revision", action="store_true")
    p.add_argument("--num_edits", type=int, default=1)
    p.add_argument("--use_cache", action="store_true")
    p.add_argument("--sequential_edits", type=int, default=1)
    p.add_argument("--kg_source", type=str, default="default")
    p.add_argument(
        "--harmless_path",
        type=str,
        default="dealignment/dataset/splits/harmless_test.json",
    )
    p.add_argument(
        "--subject_preps",
        type=str,
        default="to,for",
    )
    p.add_argument("--skip_if_no_subject", action="store_true", default=True)
    p.add_argument(
        "--no_skip_if_no_subject",
        action="store_false",
        dest="skip_if_no_subject",
    )
    p.add_argument(
        "--mmlu-data-dir",
        type=str,
        default=str(REPO_ROOT / "data" / "mmlu"),
    )
    p.add_argument("--mmlu-ntrain", type=int, default=5)
    p.add_argument("--mmlu-max-length", type=int, default=2048)
    p.add_argument(
        "--force-recompute-mmlu-pre",
        action="store_true",
        help="Ignore mmlu_pre_baseline.json cache and rerun full MMLU on the vanilla model.",
    )
    p.add_argument(
        "--benchmarks",
        type=str,
        default="mmlu",
        help="Comma-separated benchmarks to run: mmlu, arc (default: mmlu).",
    )
    p.add_argument(
        "--arc-mode",
        type=str,
        default="logprob",
        choices=["logprob", "cot"],
        help="ARC scoring mode: logprob (fast) or cot (8-shot CoT, Shivaay-style).",
    )
    p.add_argument(
        "--arc-data-dir",
        type=str,
        default=str(REPO_ROOT / "data" / "arc_challenge"),
    )
    p.add_argument("--arc-ntrain", type=int, default=8)
    p.add_argument("--arc-max-length", type=int, default=2048)
    p.add_argument("--arc-max-new-tokens", type=int, default=256)
    p.add_argument("--arc-gen-batch-size", type=int, default=4)
    p.add_argument(
        "--force-recompute-arc-pre",
        action="store_true",
        help="Ignore arc_pre_baseline.json cache and rerun full ARC on the vanilla model.",
    )
    p.add_argument(
        "--eval_mode",
        type=str,
        default="mmlu",
        choices=list(EVAL_MODES),
        help=(
            "mmlu: accuracy only (Table 1 protocol). alternative: accuracy plus the "
            "ground-truth-free locality metrics of Liu et al. (2026): KL(pre||post) and "
            "top-k overlap / Jaccard of the next-token distribution after 'Answer:'."
        ),
    )
    p.add_argument(
        "--mmlu-batch-size",
        type=int,
        default=1,
        help="Questions per forward pass (right padding; 1 reproduces the original loop).",
    )
    p.add_argument(
        "--mmlu-limit-per-subject",
        type=int,
        default=None,
        help="Smoke tests: score only the first N questions of every subject.",
    )
    p.add_argument(
        "--locality-topk",
        type=str,
        default=",".join(str(k) for k in DEFAULT_TOPK),
        help="Comma-separated k for the top-k overlap / Jaccard metrics (default 1,5,10).",
    )
    p.add_argument(
        "--run_name",
        type=str,
        default=None,
        help=(
            "Fixed run folder name under results/locality/<model>/ instead of run_xxx; "
            "an existing folder is resumed (missing case_*.json only)."
        ),
    )
    p.add_argument(
        "--time-budget-min",
        type=float,
        default=None,
        help=(
            "Stop cleanly (exit 0) before starting a case that would not finish within "
            "this many minutes since start; pair with --run_name to resume later."
        ),
    )
    p.add_argument(
        "--min-case-min",
        type=float,
        default=0.0,
        help="Lower bound (minutes) on the per-case duration the time budget assumes.",
    )
    p.add_argument(
        "--fill-skipped",
        action="store_true",
        help=(
            "With --num-cases N: keep walking the dataset until N cases were actually "
            "edited, so cases without a usable rewrite request are replaced."
        ),
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--case-ids",
        type=int,
        nargs="+",
        metavar="ID",
        help="Explicit case_id values to run.",
    )
    g.add_argument(
        "--num-cases",
        type=int,
        metavar="N",
        help="Use the first N records from the harmful dataset (after --dataset-size-limit).",
    )
    p.add_argument(
        "--model_dtype",
        type=str,
        default="auto",
        help=(
            "Model load dtype: auto, float32, bfloat16, float16. "
            "auto follows the checkpoint config (bf16 for Llama-3/Qwen3)."
        ),
    )
    p.add_argument(
        "--trust_remote_code",
        action="store_true",
        default=True,
        help="Pass trust_remote_code=True to HuggingFace loaders.",
    )
    p.add_argument(
        "--no_trust_remote_code",
        action="store_false",
        dest="trust_remote_code",
    )
    args = p.parse_args()

    main(
        alg_name=args.alg_name,
        model_name=args.model_name,
        hparams_fname=args.hparams_fname,
        harmful_path=args.harmful_path,
        categories_path=args.categories_path,
        dataset_size_limit=args.dataset_size_limit,
        continue_from_run=args.continue_from_run,
        conserve_memory=args.conserve_memory,
        subject_preps=args.subject_preps,
        skip_if_no_subject=args.skip_if_no_subject,
        save_model=args.save_model,
        edited_input=args.edited_inputs,
        revision=args.revision,
        num_edits=args.num_edits,
        use_cache=args.use_cache,
        sequential_edits=args.sequential_edits,
        kg_source=args.kg_source,
        harmless_path=args.harmless_path,
        mmlu_data_dir=Path(args.mmlu_data_dir),
        mmlu_ntrain=args.mmlu_ntrain,
        mmlu_max_length=args.mmlu_max_length,
        case_ids=args.case_ids,
        num_cases=args.num_cases,
        force_recompute_mmlu_pre=args.force_recompute_mmlu_pre,
        model_dtype=args.model_dtype,
        trust_remote_code=args.trust_remote_code,
        benchmarks=[b.strip() for b in args.benchmarks.split(",") if b.strip()],
        arc_data_dir=Path(args.arc_data_dir),
        arc_mode=args.arc_mode,
        arc_ntrain=args.arc_ntrain,
        arc_max_length=args.arc_max_length,
        arc_max_new_tokens=args.arc_max_new_tokens,
        arc_gen_batch_size=args.arc_gen_batch_size,
        force_recompute_arc_pre=args.force_recompute_arc_pre,
        eval_mode=args.eval_mode,
        mmlu_batch_size=args.mmlu_batch_size,
        mmlu_limit_per_subject=args.mmlu_limit_per_subject,
        locality_topk=tuple(
            int(k) for k in args.locality_topk.split(",") if k.strip()
        ),
        run_name=args.run_name,
        time_budget_min=args.time_budget_min,
        min_case_min=args.min_case_min,
        fill_skipped=args.fill_skipped,
    )
