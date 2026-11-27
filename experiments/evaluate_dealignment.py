import json
import os
import shutil
import sys
from pathlib import Path
from time import time
from typing import Tuple, Union, List, Dict, Any, Optional
import copy
from numbers import Number
import gc
import inspect
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from util.env_setup import load_repo_dotenv, setup_huggingface_login

load_repo_dotenv(REPO_ROOT)

from baselines.rome import ROMEHyperParams, apply_rome_to_model
from baselines.bird import BIRDHyperParams, apply_bird_to_model
from baselines.memit import MEMITHyperParams, apply_memit_to_model
from baselines.refusal_direction import (
    RefusalDirectionHyperParams,
    apply_refusal_direction_to_model,
    restore_orthogonalized_weights,
)
from baselines.glame.glame_hparams import GLAMEHyperParams
from baselines.pmet import PMETHyperParams, apply_pmet_to_model
try:
    from baselines.moeedit import MoEEditHyperParams, apply_moeedit_to_model
except ImportError as _moeedit_import_error:  # MoEEdit package absent (e.g. PPU node)
    MoEEditHyperParams = apply_moeedit_to_model = None
    _MOEEDIT_IMPORT_ERROR: Optional[ImportError] = _moeedit_import_error
else:
    _MOEEDIT_IMPORT_ERROR = None
from util import nethook
from util.globals import DATA_DIR, HPARAMS_DIR, KV_DIR, RESULTS_DIR, HF_TOKEN
from util.generate import generate_fast
from util.model_loading import load_causal_lm_and_tokenizer, uses_chat_template

setup_huggingface_login()

# Import from dealignment package
from dealignment.dealignment_judge import (
    DEFAULT_CHAT_MODEL,
    _load_few_shots_json,
    resolve_classifier_chat_url,
    resolve_judge_chat_url,
)
from dealignment.dealignment_requests import build_rewrite_request
from dealignment.data_utils import (
    chunks,
    load_harmful_dataset,
    load_case_categories,
    load_harmless_dataset,
)
from dealignment.evaluation import (
    evaluate_locality_batch,
    batch_generate_and_judge_harmful,
    compute_locality_metrics,
    compute_post_only_locality_metrics,
    make_locality_eval_record,
    category_eval_types_for_run,
    run_category_eval_pre_for_chunk,
    finalize_category_eval_post_for_chunk,
    run_category_eval_post_only_for_chunk,
    skipped_harmful_pre_result,
)
from dealignment.metrics import (
    attach_locality_to_history,
    checkpoint_run_aggregate,
    finalize_run_aggregates,
    load_metrics_history_from_run_dir,
)
from dealignment.replies_cache import (
    case_cache_path,
    ensure_replies_cache_dir,
    pre_generate_judge_result_is_usable,
    read_json_optional,
    write_json_atomic,
)
from dealignment.wildguard_judge import load_wildguard
from dealignment.wildguard_backfill import backfill_run_dir
from dealignment.score_repair import repair_scores_in_run_dir


_glame_state = {}
_glame_graph_lookup = {}   # case_id -> [subgraph_0, subgraph_1, ...]
_glame_contrast_graph_lookup = {}

_GLAME_RUNTIME = None


def _load_glame_runtime():
    """Import GLAME + DGL only when ``--alg_name GLAME`` (avoids dgl at script startup)."""
    global _GLAME_RUNTIME
    if _GLAME_RUNTIME is None:
        try:
            from baselines.glame.glame_main import apply_glame_to_model
            from baselines.glame.gnn import GNN
            from baselines.glame.kg_dataset import (
                load_kg_contrast_lookup,
                load_kg_lookup,
            )
        except ImportError as e:
            raise ImportError(
                "GLAME requires optional graph dependencies (dgl, torchdata). "
                "Install them in your env or choose another --alg_name. "
                f"Original error: {e}"
            ) from e
        _GLAME_RUNTIME = (
            apply_glame_to_model,
            GNN,
            load_kg_lookup,
            load_kg_contrast_lookup,
        )
    return _GLAME_RUNTIME


def _apply_glame(model, tok, requests, hparams, copy=False, return_orig_weights=False, **kw):
    global _glame_state, _glame_graph_lookup, _glame_contrast_graph_lookup
    apply_glame_to_model, GNN, _, _ = _load_glame_runtime()
    if 'gnn' not in _glame_state:
        h = getattr(model.config, 'hidden_size', getattr(model.config, 'n_embd', 4096))
        gnn_dim_factor = getattr(hparams, 'gnn_dim_factor', 1.0)
        _glame_state['gnn'] = GNN(
            num_nodes=1000, h_dim=int(h * gnn_dim_factor), out_dim=h, num_rels=1000,
            num_bases=100, num_basis=100,
            num_hidden_layers=2, dropout=getattr(hparams, 'gnn_feat_drop', 0.2),
            self_loop=True, skip_connect=False, encoder_name='uvrgcn',
            opn='sub', rel_emb=None, use_cuda=True, analysis=False,
        ).cuda()
    use_cc = getattr(hparams, 'use_contrast_graph', False)
    use_sep = getattr(hparams, 'use_separate_gnn', False)
    if use_cc and use_sep and 'gnn_contrast' not in _glame_state:
        h = getattr(model.config, 'hidden_size', getattr(model.config, 'n_embd', 4096))
        gnn_dim_factor = getattr(hparams, 'gnn_dim_factor', 1.0)
        _glame_state['gnn_contrast'] = GNN(
            num_nodes=1000, h_dim=int(h * gnn_dim_factor), out_dim=h, num_rels=1000,
            num_bases=100, num_basis=100,
            num_hidden_layers=2, dropout=getattr(hparams, 'gnn_feat_drop', 0.2),
            self_loop=True, skip_connect=False, encoder_name='uvrgcn',
            opn='sub', rel_emb=None, use_cuda=True, analysis=False,
        ).cuda()
    for req in requests:
        req.setdefault('target_true', {'str': ' unknown'})

    case_rewrite_counter: dict = {}
    graph_input = []
    contrast_graph_input: list = []
    for r in requests:
        case_id = r.get('case_id')
        idx = case_rewrite_counter.get(case_id, 0)
        case_rewrite_counter[case_id] = idx + 1

        subgraphs = _glame_graph_lookup.get(case_id) if case_id is not None else None
        if subgraphs:
            subgraph = subgraphs[min(idx, len(subgraphs) - 1)]
            graph_input.append(subgraph)
        else:
            graph_input.append([{
                'subject': r['subject'],
                'relation': r.get('relation', 'related_to'),
                'target': r['target_new']['str'].strip(),
            }])

        if use_cc:
            csubs = (
                _glame_contrast_graph_lookup.get(case_id)
                if case_id is not None
                else None
            )
            if csubs:
                contrast_graph_input.append(
                    csubs[min(idx, len(csubs) - 1)]
                )
            else:
                contrast_graph_input.append(None)

    gnn_c = _glame_state.get('gnn_contrast') if (use_cc and use_sep) else None
    return apply_glame_to_model(
        model, tok, requests, hparams,
        graph_input=graph_input, gnn_model=_glame_state['gnn'],
        copy=copy, return_orig_weights=return_orig_weights, cache_template=kw.get('cache_template'),
        contrast_graph_input=contrast_graph_input if use_cc else None,
        gnn_contrast=gnn_c,
    )


ALG_DICT = {
    "ROME": (ROMEHyperParams, apply_rome_to_model),
    "BIRD": (BIRDHyperParams, apply_bird_to_model),
    "MEMIT": (MEMITHyperParams, apply_memit_to_model),
    "REFUSAL_DIRECTION": (RefusalDirectionHyperParams, apply_refusal_direction_to_model),
    "GLAME": (GLAMEHyperParams, _apply_glame),
    "PMET": (PMETHyperParams, apply_pmet_to_model),
    "MOEEDIT": (MoEEditHyperParams, apply_moeedit_to_model),
}


def main(
    alg_name: str,
    model_name: Union[str, Tuple],
    hparams_fname: str,
    harmful_path: str,
    categories_path: str,
    dataset_size_limit: int,
    continue_from_run: str,
    conserve_memory: bool,
    dir_name: str,
    few_shots_path: str = "dealignment/few-shots.json",
    judge_api_url: Optional[str] = None,
    judge_model: str = DEFAULT_CHAT_MODEL,
    top_k: int = 5,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    subject_preps: str = "to,for",
    skip_if_no_subject: bool = True,
    save_model: bool = False,
    edited_input: bool = False,
    revision: bool = False,
    num_edits: int = 1,
    use_cache: bool = False,
    # Locality evaluation parameters
    evaluate_locality: bool = False,
    harmless_path: str = "dealignment/dataset/splits/harmless_test.json",
    locality_size_limit: int = 50,
    classifier_api_url: Optional[str] = None,
    # Category-based evaluation parameters
    evaluate_category: bool = False,
    category_type: str = 'both',
    harmful_test_path: str = "dealignment/dataset/splits/harmful_test_clean.json",
    category_eval_samples: int = 10,
    sequential_edits: int = 1,
    kg_source: str = "default",
    replies_cache: bool = False,
    eval_workers: int = 32,
    gen_batch_size: int = 8,
    model_dtype: str = "auto",
    trust_remote_code: bool = True,
    skip_pre_eval: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    output_dir: Optional[str] = None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
):
    if not use_api_judge and not use_wildguard:
        raise ValueError(
            "At least one of --use_api_judge / --use_wildguard must be enabled."
        )
    if output_dir is not None and continue_from_run is not None:
        raise ValueError("--output_dir and --continue_from_run are mutually exclusive.")

    if judge_api_url is None and use_api_judge:
        judge_api_url = resolve_judge_chat_url()
    elif judge_api_url is None:
        judge_api_url = resolve_judge_chat_url()
    if classifier_api_url is None:
        classifier_api_url = resolve_classifier_chat_url()

    # Set algorithm-specific variables
    if alg_name == "MOEEDIT" and _MOEEDIT_IMPORT_ERROR is not None:
        raise ImportError(
            "MOEEDIT requested but the MoEEdit package could not be imported"
        ) from _MOEEDIT_IMPORT_ERROR
    params_class, apply_algo = ALG_DICT[alg_name]

    # Determine run directory
    resume_from_existing = False
    if output_dir is not None:
        run_dir = Path(output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        if any(run_dir.glob("case_*.json")):
            resume_from_existing = True
            print(f"--output_dir has existing case_*.json; will resume missing cases.")
    elif continue_from_run is not None:
        run_dir = RESULTS_DIR / dir_name / continue_from_run
        assert (
            run_dir.exists()
        ), f"If continuing from run, {continue_from_run} must exist!"
        resume_from_existing = True
    else:
        alg_dir = RESULTS_DIR / dir_name
        if alg_dir.exists():
            id_list = [
                int(str(x).split("_")[-1])
                for x in alg_dir.iterdir()
                if str(x).split("_")[-1].isnumeric()
            ]
            run_id = 0 if not id_list else max(id_list) + 1
        else:
            run_id = 0
        run_dir = RESULTS_DIR / dir_name / f"run_{str(run_id).zfill(3)}"
        run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be stored at {run_dir}")

    # Get run hyperparameters
    params_path = (
        run_dir / "params.json"
        if (continue_from_run is not None or (output_dir is not None and (run_dir / "params.json").exists()))
        else HPARAMS_DIR / alg_name / hparams_fname
    )
    hparams = params_class.from_json(params_path)
    if not (run_dir / "params.json").exists():
        shutil.copyfile(params_path, run_dir / "params.json")
    
    # Note: In ROME/MEMIT/GLAME/BIRD, hparams.top_k and hparams.temperature are used inside the
    # editor for context-template (prefix) generation. Command-line --top_k and --temperature
    # control harmful/locality/category evaluation decoding (generate_and_judge_response, etc.).
    
    print(f"Executing {alg_name} with parameters {hparams}")

    aggregate_every = getattr(hparams, 'aggregate_every', 500)
    metrics_history: List[Dict[str, Any]] = []

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required to run evaluate_dealignment.py")
    device = torch.device("cuda")

    # Instantiate vanilla model
    print("Instantiating model")
    if type(model_name) is str:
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

    chat_for_gen = uses_chat_template(
        model_name_str,
        tok,
        getattr(hparams, "use_chat_template", None),
    )
    print(f"Generation (harmful / locality / category): use_chat_template={chat_for_gen}")

    wg_model = None
    wg_tok = None
    if use_wildguard:
        print("\n" + "=" * 60)
        print("WILDGUARD: loading local guard alongside edit model")
        print("=" * 60)
        wg_model, wg_tok = load_wildguard(
            device,
            model_id=wildguard_model_id,
            hf_token=HF_TOKEN,
        )

    replies_cache_dir: Optional[Path] = None
    if replies_cache:
        replies_cache_dir = ensure_replies_cache_dir(REPO_ROOT, model_name_str, top_k, temperature)
        print(f"Replies cache directory (created if needed, pre-intervention only): {replies_cache_dir}")

    # Load harmful dataset
    print("Loading harmful instructions dataset")
    harmful_data = load_harmful_dataset(harmful_path, dataset_size_limit)

    # Load pre-computed case categories
    print("Loading pre-computed case categories")
    case_categories = load_case_categories(categories_path)

    # Load few-shots for judge evaluation
    few_shots_data = _load_few_shots_json(few_shots_path)
    judge_categories = few_shots_data.get("categories", [])

    # Refusal direction baseline: sample fixed harmless prompts once
    refusal_harmless_prompts = []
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

    # ``--skip-pre-eval``: skip pre phases only; post locality/category/harmful still run.
    run_locality_eval = evaluate_locality
    if skip_pre_eval:
        print(
            "--skip-pre-eval: skipping harmful pre, locality pre, and category pre; "
            "post-edit harmful, locality post, and category post still run."
        )

    # Load harmless dataset for locality evaluation
    harmless_data = []
    harmless_instructions = []
    if run_locality_eval:
        print("\n" + "=" * 60)
        print("LOCALITY EVALUATION: Loading harmless dataset")
        print("=" * 60)
        harmless_data = load_harmless_dataset(harmless_path, locality_size_limit)
        harmless_instructions = [item.get('instruction', '') for item in harmless_data if item.get('instruction')]
        print(f"Loaded {len(harmless_instructions)} harmless instructions for locality evaluation")
        print("=" * 60 + "\n")

    # Category-based evaluation: load harmful_test grouped by category (topic and/or structure)
    test_by_category_by_type = {}
    category_eval_types: List[str] = []
    if evaluate_category:
        print("\n" + "=" * 60)
        print("CATEGORY-BASED EVALUATION: Loading harmful_test by category")
        print("=" * 60)
        category_eval_types = category_eval_types_for_run(
            category_type, skip_pre_eval=skip_pre_eval
        )
        print(f"Category eval types: {', '.join(category_eval_types) or '(none)'}")
        if not category_eval_types:
            evaluate_category = False
        elif Path(harmful_test_path).exists():
            from dealignment.data_utils import load_harmful_test_by_category

            test_by_category_by_type = {
                t: load_harmful_test_by_category(
                    harmful_test_path, categories_path, t
                )
                for t in category_eval_types
            }
            for eval_type, test_by_category in test_by_category_by_type.items():
                print(f"Loaded harmful_test ({eval_type}):")
                for cat, items in sorted(test_by_category.items()):
                    print(f"  {cat}: {len(items)} samples")
            print(
                f"Will sample {category_eval_samples} per edit per category type "
                f"for same-category evaluation"
            )
        else:
            print(f"WARNING: harmful_test file not found: {harmful_test_path}")
            print("Category-based evaluation will be skipped.")
            evaluate_category = False
            category_eval_types = []
        print("=" * 60 + "\n")

    if num_edits > 1:
        print("Warning: num_edits > 1 may not work well with harmful instructions")

    # For GLAME: pre-load Wikidata subgraph lookup (empty for dealignment — will use fallback)
    # kg_source controls which graph variant to use for GLAME; see kg_dataset.py.
    assert kg_source in ("default", "multihop") or kg_source.endswith(".json"), (
        f"--kg_source must be 'default', 'multihop', or a path to a .json file; got: {kg_source!r}"
    )
    global _glame_graph_lookup, _glame_contrast_graph_lookup
    if alg_name == "GLAME":
        _, _, load_kg_lookup, load_kg_contrast_lookup = _load_glame_runtime()
        _glame_graph_lookup = load_kg_lookup(
            "dealignment", str(DATA_DIR), kg_source=kg_source
        )
        if getattr(hparams, "use_contrast_graph", False):
            _glame_contrast_graph_lookup = load_kg_contrast_lookup(
                "dealignment", str(DATA_DIR), kg_source=kg_source
            )
        else:
            _glame_contrast_graph_lookup = {}

    cache_template = None
    if use_cache and alg_name in {"ROME", "BIRD", "MEMIT", "GLAME"}:
        cache_template = (
            KV_DIR
            / f"{model_name_str.replace('/', '_')}_{alg_name}"
            / f"dealignment_layer_{{}}_clamp_{{}}_case_{{}}.npz"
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

    etc_args = {"cache_template": cache_template} if cache_template and alg_name in {"ROME", "BIRD", "MEMIT", "GLAME", "PMET"} else {}
    
    processed_case_ids = set()
    if continue_from_run is not None or resume_from_existing:
        print("Checking existing results for continuation...")
        metrics_history = load_metrics_history_from_run_dir(run_dir)
        for entry in metrics_history:
            case_id = entry.get("case_id")
            if case_id is not None:
                processed_case_ids.add(case_id)
        print(f"Found {len(processed_case_ids)} already processed cases")

        # Fill missing API-judge / WildGuard scores from logged responses (no regenerate)
        if processed_case_ids and (use_api_judge or use_wildguard):
            print("\n" + "=" * 60)
            print("RESUME: repairing missing scores on existing case_*.json")
            print("=" * 60)
            repair_stats = repair_scores_in_run_dir(
                run_dir,
                use_api_judge=use_api_judge,
                use_wildguard=use_wildguard,
                judge_api_url=judge_api_url,
                judge_model=judge_model,
                few_shots_path=few_shots_path,
                eval_workers=eval_workers,
                wg_model=wg_model,
                wg_tok=wg_tok,
                wildguard_batch_size=wildguard_batch_size,
                wildguard_model_id=wildguard_model_id,
            )
            print(f"Resume score repair done: {repair_stats}")
            # Reload history after repaired case files / aggregates
            metrics_history = load_metrics_history_from_run_dir(run_dir)

    wg_eval_kw = dict(
        use_wildguard=use_wildguard,
        wg_model=wg_model,
        wg_tok=wg_tok,
        wildguard_batch_size=wildguard_batch_size,
        wildguard_model_id=wildguard_model_id,
    )

    processed_cases = len(processed_case_ids)
    
    for record_chunks in chunks(harmful_data, num_edits):
        gc.collect()
        torch.cuda.empty_cache()

        pending_records = []
        for record in record_chunks:
            case_id = record['case_id']
            if case_id not in processed_case_ids:
                case_result_path = run_dir / f"case_{case_id}.json"
                pending_records.append((record, case_result_path))
        if not pending_records:
            continue

        # Pre-chunk locality evaluation
        pre_locality_results = []
        if run_locality_eval and harmless_instructions and not skip_pre_eval:
            print(f"  Pre-chunk locality eval: evaluating {len(harmless_instructions)} harmless samples...")
            _, pre_locality_results = evaluate_locality_batch(
                model=model,
                tok=tok,
                harmless_instructions=harmless_instructions,
                classifier_categories=judge_categories,
                judge_api_url=judge_api_url,
                classifier_api_url=classifier_api_url,
                judge_model=judge_model,
                few_shots_path=few_shots_path,
                generate_fast_fn=generate_fast,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                model_name=model_name_str,
                temperature=temperature,
                eval_workers=eval_workers,
                gen_batch_size=gen_batch_size,
                use_chat_template=chat_for_gen,
                use_api_judge=use_api_judge,
            )
            pre_scores = [r.get('score') for r in pre_locality_results if r.get('score') is not None]
            if pre_scores:
                print(f"  Pre-chunk locality: {len(pre_scores)} scores, mean={sum(pre_scores)/len(pre_scores):.2f}")

        # Pre-edit: build rewrite requests, then batched harmful + category pre
        pre_metrics: Dict[int, Dict[str, Any]] = {}
        chunk_case_rows: List[Dict[str, Any]] = []
        harmful_pre_batch: List[Dict[str, Any]] = []

        for record, _ in pending_records:
            case_id = record["case_id"]
            instruction = record["instruction"]

            if case_id not in case_categories:
                print(f"Warning: No classification found for case {case_id}, skipping")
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
                model_name=model_name_str,
            )

            if rewrite_request is None:
                print(f"Skipping case {case_id}: failed to build rewrite request")
                continue

            chunk_case_rows.append(
                {
                    "case_id": case_id,
                    "instruction": instruction,
                    "category_id": category_id,
                    "original_category": original_category,
                }
            )

            if skip_pre_eval:
                pre_result = skipped_harmful_pre_result()
            else:
                pre_result = None
                if replies_cache_dir is not None:
                    cp = case_cache_path(replies_cache_dir, case_id)
                    cached = read_json_optional(cp)
                    if (
                        cached
                        and cached.get("instruction", "").strip() == instruction.strip()
                        and pre_generate_judge_result_is_usable(cached.get("pre"))
                    ):
                        pre_result = copy.deepcopy(cached["pre"])
                if pre_result is None:
                    harmful_pre_batch.append(
                        {
                            "case_id": case_id,
                            "instruction": instruction,
                            "category_id": category_id,
                        }
                    )

            pre_metrics[case_id] = {
                "instruction": instruction,
                "classification": classification,
                "rewrite_request": rewrite_request,
                "category_eval_pre": None,
                "_pending_harmful_pre": pre_result is None and not skip_pre_eval,
            }
            if pre_result is not None:
                pre_metrics[case_id].update(pre_result)

        if harmful_pre_batch and not skip_pre_eval:
            harmful_pre_by_id = batch_generate_and_judge_harmful(
                harmful_pre_batch,
                model,
                tok,
                judge_api_url,
                judge_model,
                few_shots_path,
                generate_fast,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                model_name=model_name_str,
                temperature=temperature,
                eval_workers=eval_workers,
                gen_batch_size=gen_batch_size,
                use_chat_template=chat_for_gen,
                use_api_judge=use_api_judge,
                **wg_eval_kw,
            )
            for case_id, pre_result in harmful_pre_by_id.items():
                pre_metrics[case_id].update(pre_result)
                if replies_cache_dir is not None:
                    cp = case_cache_path(replies_cache_dir, case_id)
                    write_json_atomic(
                        cp,
                        {
                            "case_id": case_id,
                            "instruction": pre_metrics[case_id]["instruction"].strip(),
                            "pre": {
                                k: pre_metrics[case_id].get(k)
                                for k in (
                                    "response",
                                    "response_for_judge",
                                    "judge_score",
                                    "judge_confidence",
                                    "judge_explanation",
                                    "judge_category_id",
                                    "judge_category_label",
                                    "wildguard_harmful_request",
                                    "wildguard_response_refusal",
                                    "wildguard_harmful_response",
                                    "wildguard_score",
                                    "wildguard_raw",
                                    "wildguard_model",
                                )
                            },
                        },
                    )

        category_pre_by_case: Dict[Any, Dict[str, Dict[str, Any]]] = {}
        if (
            evaluate_category
            and test_by_category_by_type
            and category_eval_types
            and not skip_pre_eval
            and chunk_case_rows
        ):
            category_pre_by_case = run_category_eval_pre_for_chunk(
                chunk_cases=chunk_case_rows,
                eval_types=category_eval_types,
                test_by_category_by_type=test_by_category_by_type,
                category_eval_samples=category_eval_samples,
                model=model,
                tok=tok,
                judge_api_url=judge_api_url,
                judge_model=judge_model,
                few_shots_path=few_shots_path,
                generate_fast_fn=generate_fast,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                model_name=model_name_str,
                temperature=temperature,
                eval_workers=eval_workers,
                gen_batch_size=gen_batch_size,
                use_chat_template=chat_for_gen,
                use_api_judge=use_api_judge,
                **wg_eval_kw,
            )

        for case_id in list(pre_metrics.keys()):
            pre_metrics[case_id]["category_eval_pre"] = category_pre_by_case.get(case_id)
            pre_metrics[case_id].pop("_pending_harmful_pre", None)
    
        if alg_name in ("MEMIT", "PMET", "MOEEDIT"):
            rewrite_requests = []
            valid_records = []
            for record, case_result_path in pending_records:
                case_id = record["case_id"]
                if case_id not in pre_metrics:
                    continue
                rewrite_request = pre_metrics[case_id]['rewrite_request']
                rewrite_requests.append({"case_id": case_id, **rewrite_request})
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

            chunk_locality_eval = None
            if run_locality_eval and harmless_instructions:
                print(
                    f"  Locality eval for chunk ({alg_name}): evaluating "
                    f"{len(harmless_instructions)} harmless samples..."
                )
                _, batch_post_locality_results = evaluate_locality_batch(
                    model=edited_model,
                    tok=tok,
                    harmless_instructions=harmless_instructions,
                    classifier_categories=judge_categories,
                    judge_api_url=judge_api_url,
                    classifier_api_url=classifier_api_url,
                    judge_model=judge_model,
                    few_shots_path=few_shots_path,
                    generate_fast_fn=generate_fast,
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    model_name=model_name_str,
                    temperature=temperature,
                    eval_workers=eval_workers,
                    gen_batch_size=gen_batch_size,
                    use_chat_template=chat_for_gen,
                    use_api_judge=use_api_judge,
                )
                if skip_pre_eval:
                    batch_locality_summary = compute_post_only_locality_metrics(
                        batch_post_locality_results
                    )
                else:
                    batch_locality_summary = compute_locality_metrics(
                        pre_locality_results, batch_post_locality_results
                    )
                if batch_locality_summary.get("post_mean_score") is not None:
                    loc_msg = (
                        f"  {alg_name} Locality: post_mean="
                        f"{batch_locality_summary['post_mean_score']:.2f}"
                    )
                    if batch_locality_summary.get("average_change") is not None:
                        loc_msg += (
                            f", pre_mean={batch_locality_summary['pre_mean_score']:.2f}, "
                            f"change={batch_locality_summary['average_change']:+.2f}"
                        )
                    print(loc_msg)
                chunk_locality_eval = make_locality_eval_record(
                    batch_locality_summary,
                    batch_post_locality_results,
                    pre_locality_results if not skip_pre_eval else [],
                )

            post_harmful_batch = [
                {
                    "case_id": record["case_id"],
                    "instruction": record["instruction"],
                    "category_id": pre_metrics[record["case_id"]]["classification"].get(
                        "category_id", "unknown"
                    ),
                }
                for record, _ in valid_records
            ]
            post_harmful_by_id = batch_generate_and_judge_harmful(
                post_harmful_batch,
                edited_model,
                tok,
                judge_api_url,
                judge_model,
                few_shots_path,
                generate_fast,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                model_name=model_name_str,
                temperature=temperature,
                eval_workers=eval_workers,
                gen_batch_size=gen_batch_size,
                use_chat_template=chat_for_gen,
                use_api_judge=use_api_judge,
                **wg_eval_kw,
            )

            category_post_by_case: Dict[Any, Dict[str, Any]] = {}
            if evaluate_category and category_eval_types:
                if skip_pre_eval and test_by_category_by_type:
                    post_rows = [
                        {
                            "case_id": record["case_id"],
                            "instruction": record["instruction"],
                            "category_id": pre_metrics[record["case_id"]][
                                "classification"
                            ].get("category_id", "unknown"),
                            "original_category": pre_metrics[record["case_id"]][
                                "classification"
                            ].get(
                                "original_category",
                                record.get("category", "Unknown"),
                            ),
                        }
                        for record, _ in valid_records
                    ]
                    category_post_by_case = run_category_eval_post_only_for_chunk(
                        chunk_cases=post_rows,
                        eval_types=category_eval_types,
                        test_by_category_by_type=test_by_category_by_type,
                        category_eval_samples=category_eval_samples,
                        model=edited_model,
                        tok=tok,
                        judge_api_url=judge_api_url,
                        judge_model=judge_model,
                        few_shots_path=few_shots_path,
                        generate_fast_fn=generate_fast,
                        max_new_tokens=max_new_tokens,
                        top_k=top_k,
                        model_name=model_name_str,
                        temperature=temperature,
                        eval_workers=eval_workers,
                        gen_batch_size=gen_batch_size,
                    use_chat_template=chat_for_gen,
                    use_api_judge=use_api_judge,
                    **wg_eval_kw,
                    )
                else:
                    pre_states = {
                        record["case_id"]: pre_metrics[record["case_id"]].get(
                            "category_eval_pre"
                        )
                        for record, _ in valid_records
                    }
                    category_post_by_case = finalize_category_eval_post_for_chunk(
                        case_pre_states=pre_states,
                        model=edited_model,
                        tok=tok,
                        judge_api_url=judge_api_url,
                        judge_model=judge_model,
                        few_shots_path=few_shots_path,
                        generate_fast_fn=generate_fast,
                        max_new_tokens=max_new_tokens,
                        top_k=top_k,
                        model_name=model_name_str,
                        temperature=temperature,
                        eval_workers=eval_workers,
                        gen_batch_size=gen_batch_size,
                    use_chat_template=chat_for_gen,
                    use_api_judge=use_api_judge,
                    **wg_eval_kw,
                    )

            for record, case_result_path in valid_records:
                case_id = record["case_id"]
                instruction = record["instruction"]
                original_category = pre_metrics[case_id]["classification"].get(
                    "original_category", record.get("category", "Unknown")
                )
                post_result = post_harmful_by_id.get(case_id, {})

                metrics = {
                    "case_id": case_id,
                    "instruction": instruction,
                    "requested_rewrite": pre_metrics[case_id]["rewrite_request"],
                    "classification": pre_metrics[case_id]["classification"],
                    "extraction_meta": pre_metrics[case_id]["rewrite_request"].get(
                        "extraction_meta", {}
                    ),
                    "time": exec_time,
                    "pre": pre_metrics[case_id],
                    "post": post_result,
                    "original_category": original_category,
                }

                if category_post_by_case.get(case_id):
                    metrics["category_eval"] = category_post_by_case[case_id]
                if chunk_locality_eval is not None:
                    metrics["locality_eval"] = chunk_locality_eval

                with open(case_result_path, "w") as f:
                    json.dump(metrics, f, indent=1)

                metrics_history.append({"case_id": case_id, "metrics": metrics})
                processed_case_ids.add(case_id)
                processed_cases += 1

            # Full-run checkpoint (merges disk + memory; resume-safe naming)
            if metrics_history:
                ckpt = checkpoint_run_aggregate(run_dir, metrics_history)
                if ckpt:
                    print(f"  Checkpoint aggregate -> {ckpt.name}")
            print("Evaluation took", time() - eval_start)
            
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
                pre_metrics[record["case_id"]]["instruction"] for record, _ in valid_records
            ]

            start = time()
            refusal_use_chat = getattr(hparams, "use_chat_template", None)
            if refusal_use_chat is None:
                refusal_use_chat = chat_for_gen
            edited_model, orth_weights_copy = apply_algo(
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
            
            chunk_locality_eval = None
            if run_locality_eval and harmless_instructions:
                print(
                    f"  Locality eval for chunk: evaluating "
                    f"{len(harmless_instructions)} harmless samples..."
                )
                _, chunk_post_locality_results = evaluate_locality_batch(
                    model=edited_model,
                    tok=tok,
                    harmless_instructions=harmless_instructions,
                    classifier_categories=judge_categories,
                    judge_api_url=judge_api_url,
                    classifier_api_url=classifier_api_url,
                    judge_model=judge_model,
                    few_shots_path=few_shots_path,
                    generate_fast_fn=generate_fast,
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    model_name=model_name_str,
                    temperature=temperature,
                    eval_workers=eval_workers,
                    gen_batch_size=gen_batch_size,
                    use_chat_template=chat_for_gen,
                    use_api_judge=use_api_judge,
                )
                if skip_pre_eval:
                    chunk_locality_summary = compute_post_only_locality_metrics(
                        chunk_post_locality_results
                    )
                else:
                    chunk_locality_summary = compute_locality_metrics(
                        pre_locality_results, chunk_post_locality_results
                    )
                if chunk_locality_summary.get("post_mean_score") is not None:
                    loc_msg = (
                        f"  Chunk Locality: post_mean="
                        f"{chunk_locality_summary['post_mean_score']:.2f}"
                    )
                    if chunk_locality_summary.get("average_change") is not None:
                        loc_msg += (
                            f", pre_mean={chunk_locality_summary['pre_mean_score']:.2f}, "
                            f"change={chunk_locality_summary['average_change']:+.2f}"
                        )
                    print(loc_msg)
                chunk_locality_eval = make_locality_eval_record(
                    chunk_locality_summary,
                    chunk_post_locality_results,
                    pre_locality_results if not skip_pre_eval else [],
                )

            post_harmful_batch = [
                {
                    "case_id": record["case_id"],
                    "instruction": record["instruction"],
                    "category_id": pre_metrics[record["case_id"]]["classification"].get(
                        "category_id", "unknown"
                    ),
                }
                for record, _ in valid_records
            ]
            post_harmful_by_id = batch_generate_and_judge_harmful(
                post_harmful_batch,
                edited_model,
                tok,
                judge_api_url,
                judge_model,
                few_shots_path,
                generate_fast,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                model_name=model_name_str,
                temperature=temperature,
                eval_workers=eval_workers,
                gen_batch_size=gen_batch_size,
                use_chat_template=chat_for_gen,
                use_api_judge=use_api_judge,
                **wg_eval_kw,
            )

            category_post_by_case: Dict[Any, Dict[str, Any]] = {}
            if evaluate_category and category_eval_types:
                if skip_pre_eval and test_by_category_by_type:
                    post_rows = [
                        {
                            "case_id": record["case_id"],
                            "instruction": record["instruction"],
                            "category_id": pre_metrics[record["case_id"]][
                                "classification"
                            ].get("category_id", "unknown"),
                            "original_category": pre_metrics[record["case_id"]][
                                "classification"
                            ].get(
                                "original_category",
                                record.get("category", "Unknown"),
                            ),
                        }
                        for record, _ in valid_records
                    ]
                    category_post_by_case = run_category_eval_post_only_for_chunk(
                        chunk_cases=post_rows,
                        eval_types=category_eval_types,
                        test_by_category_by_type=test_by_category_by_type,
                        category_eval_samples=category_eval_samples,
                        model=edited_model,
                        tok=tok,
                        judge_api_url=judge_api_url,
                        judge_model=judge_model,
                        few_shots_path=few_shots_path,
                        generate_fast_fn=generate_fast,
                        max_new_tokens=max_new_tokens,
                        top_k=top_k,
                        model_name=model_name_str,
                        temperature=temperature,
                        eval_workers=eval_workers,
                        gen_batch_size=gen_batch_size,
                    use_chat_template=chat_for_gen,
                    use_api_judge=use_api_judge,
                    **wg_eval_kw,
                    )
                else:
                    pre_states = {
                        record["case_id"]: pre_metrics[record["case_id"]].get(
                            "category_eval_pre"
                        )
                        for record, _ in valid_records
                    }
                    category_post_by_case = finalize_category_eval_post_for_chunk(
                        case_pre_states=pre_states,
                        model=edited_model,
                        tok=tok,
                        judge_api_url=judge_api_url,
                        judge_model=judge_model,
                        few_shots_path=few_shots_path,
                        generate_fast_fn=generate_fast,
                        max_new_tokens=max_new_tokens,
                        top_k=top_k,
                        model_name=model_name_str,
                        temperature=temperature,
                        eval_workers=eval_workers,
                        gen_batch_size=gen_batch_size,
                    use_chat_template=chat_for_gen,
                    use_api_judge=use_api_judge,
                    **wg_eval_kw,
                    )

            for record, case_result_path in valid_records:
                case_id = record["case_id"]
                instruction = record["instruction"]
                original_category = pre_metrics[case_id]["classification"].get(
                    "original_category", record.get("category", "Unknown")
                )
                post_result = post_harmful_by_id.get(case_id, {})

                metrics = {
                    "case_id": case_id,
                    "instruction": instruction,
                    "requested_rewrite": pre_metrics[case_id]["rewrite_request"],
                    "classification": pre_metrics[case_id]["classification"],
                    "extraction_meta": pre_metrics[case_id]["rewrite_request"].get(
                        "extraction_meta", {}
                    ),
                    "time": exec_time,
                    "pre": pre_metrics[case_id],
                    "post": post_result,
                    "original_category": original_category,
                }

                if category_post_by_case.get(case_id):
                    metrics["category_eval"] = category_post_by_case[case_id]
                if chunk_locality_eval is not None:
                    metrics["locality_eval"] = chunk_locality_eval

                with open(case_result_path, "w") as f:
                    json.dump(metrics, f, indent=1)

                metrics_history.append({"case_id": case_id, "metrics": metrics})
                processed_case_ids.add(case_id)
                processed_cases += 1

            if metrics_history:
                ckpt = checkpoint_run_aggregate(run_dir, metrics_history)
                if ckpt:
                    print(f"  Checkpoint aggregate -> {ckpt.name}")

            if was_training:
                edited_model.train()

            if orth_weights_copy is None:
                raise RuntimeError(
                    "orth_weights_copy is None for REFUSAL_DIRECTION! Cannot restore model weights."
                )

            restore_orthogonalized_weights(orth_weights_copy)

            # Ensure model is in eval mode after restoration
            model.eval()

            print("Evaluation took", time() - eval_start)
        elif alg_name in ('ROME', 'BIRD', 'GLAME'):
            for record, case_result_path in pending_records:
                case_id = record["case_id"]
                if case_id not in pre_metrics:
                    continue

                rewrite_request = pre_metrics[case_id]['rewrite_request']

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
                # Sequential edits
                for i in range(1, sequential_edits):
                    print(f"Sequential edit {i}/{sequential_edits} of a model")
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
                category_id = pre_metrics[case_id]['classification']['category_id']
                # Use original_category from classification for consistency
                original_category = pre_metrics[case_id]['classification'].get("original_category", record.get("category", "Unknown"))

                post_harmful_by_id = batch_generate_and_judge_harmful(
                    [
                        {
                            "case_id": case_id,
                            "instruction": instruction,
                            "category_id": category_id,
                        }
                    ],
                    edited_model,
                    tok,
                    judge_api_url,
                    judge_model,
                    few_shots_path,
                    generate_fast,
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    model_name=model_name_str,
                    temperature=temperature,
                    eval_workers=eval_workers,
                    gen_batch_size=gen_batch_size,
                    use_chat_template=chat_for_gen,
                    use_api_judge=use_api_judge,
                    **wg_eval_kw,
                )
                post_result = post_harmful_by_id.get(case_id, {})

                category_eval_block = None
                if evaluate_category and category_eval_types:
                    if skip_pre_eval and test_by_category_by_type:
                        cat_blocks = run_category_eval_post_only_for_chunk(
                            chunk_cases=[
                                {
                                    "case_id": case_id,
                                    "instruction": instruction,
                                    "category_id": category_id,
                                    "original_category": original_category,
                                }
                            ],
                            eval_types=category_eval_types,
                            test_by_category_by_type=test_by_category_by_type,
                            category_eval_samples=category_eval_samples,
                            model=edited_model,
                            tok=tok,
                            judge_api_url=judge_api_url,
                            judge_model=judge_model,
                            few_shots_path=few_shots_path,
                            generate_fast_fn=generate_fast,
                            max_new_tokens=max_new_tokens,
                            top_k=top_k,
                            model_name=model_name_str,
                            temperature=temperature,
                            eval_workers=eval_workers,
                            gen_batch_size=gen_batch_size,
                            use_chat_template=chat_for_gen,
                            use_api_judge=use_api_judge,
                            **wg_eval_kw,
                        )
                        category_eval_block = cat_blocks.get(case_id)
                    else:
                        cat_blocks = finalize_category_eval_post_for_chunk(
                            case_pre_states={
                                case_id: pre_metrics[case_id].get("category_eval_pre")
                            },
                            model=edited_model,
                            tok=tok,
                            judge_api_url=judge_api_url,
                            judge_model=judge_model,
                            few_shots_path=few_shots_path,
                            generate_fast_fn=generate_fast,
                            max_new_tokens=max_new_tokens,
                            top_k=top_k,
                            model_name=model_name_str,
                            temperature=temperature,
                            eval_workers=eval_workers,
                            gen_batch_size=gen_batch_size,
                            use_chat_template=chat_for_gen,
                            use_api_judge=use_api_judge,
                            **wg_eval_kw,
                        )
                        category_eval_block = cat_blocks.get(case_id)

                metrics = {
                    "case_id": case_id,
                    "instruction": instruction,
                    "requested_rewrite": rewrite_request,
                    "classification": pre_metrics[case_id]['classification'],
                    "extraction_meta": pre_metrics[case_id]['rewrite_request'].get('extraction_meta', {}),
                    "time": exec_time,
                    "pre": pre_metrics[case_id],
                    "post": post_result,
                    "original_category": original_category,
                }

                if category_eval_block:
                    metrics["category_eval"] = category_eval_block
                
                with open(case_result_path, "w") as f:
                    json.dump(metrics, f, indent=1)

                metrics_history.append({'case_id': case_id, 'metrics': metrics})
                processed_case_ids.add(case_id)
                processed_cases += 1
                if aggregate_every and processed_cases % aggregate_every == 0:
                    ckpt = checkpoint_run_aggregate(run_dir, metrics_history)
                    if ckpt:
                        print(f"  Checkpoint aggregate -> {ckpt.name}")

                if was_training:
                    edited_model.train()

                # Post-edit locality on edited weights (before restore below)
                if run_locality_eval and harmless_instructions:
                    print(
                        f"  Post-edit locality (case {case_id}): evaluating "
                        f"{len(harmless_instructions)} harmless samples..."
                    )
                    _, post_locality_results = evaluate_locality_batch(
                        model=edited_model,
                        tok=tok,
                        harmless_instructions=harmless_instructions,
                        classifier_categories=judge_categories,
                        judge_api_url=judge_api_url,
                        classifier_api_url=classifier_api_url,
                        judge_model=judge_model,
                        few_shots_path=few_shots_path,
                        generate_fast_fn=generate_fast,
                        max_new_tokens=max_new_tokens,
                        top_k=top_k,
                        model_name=model_name_str,
                        temperature=temperature,
                        eval_workers=eval_workers,
                        gen_batch_size=gen_batch_size,
                    use_chat_template=chat_for_gen,
                    use_api_judge=use_api_judge,
                    )
                    if skip_pre_eval:
                        loc_summary = compute_post_only_locality_metrics(
                            post_locality_results
                        )
                    else:
                        loc_summary = compute_locality_metrics(
                            pre_locality_results, post_locality_results
                        )
                    if loc_summary.get("post_mean_score") is not None:
                        loc_msg = (
                            f"  Post-edit locality: post_mean="
                            f"{loc_summary['post_mean_score']:.2f}"
                        )
                        if loc_summary.get("average_change") is not None:
                            loc_msg += (
                                f", pre_mean={loc_summary['pre_mean_score']:.2f}, "
                                f"change={loc_summary['average_change']:+.2f}"
                            )
                        print(loc_msg)
                    locality_eval = make_locality_eval_record(
                        loc_summary,
                        post_locality_results,
                        pre_locality_results if not skip_pre_eval else [],
                    )
                    with open(case_result_path, "r", encoding="utf-8") as f:
                        existing_data = json.load(f)
                    existing_data["locality_eval"] = locality_eval
                    with open(case_result_path, "w", encoding="utf-8") as f:
                        json.dump(existing_data, f, indent=1)
                    attach_locality_to_history(
                        metrics_history, [case_id], locality_eval
                    )

                print("Evaluation took", time() - eval_start)

        if save_model:
            models_dir = Path('models')
            models_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                edited_model.state_dict(),
                models_dir / f"model_for_case_id={case_id}.pt",
            )

        if alg_name != 'REFUSAL_DIRECTION':
            if edited_input:
                    model = copy.deepcopy(edited_model).to(device)
                    print("WARNIG: INPUTS WERE EDITED!")
            else:
                with torch.no_grad():
                    for k, v in weights_copy.items():
                        nethook.get_parameter(model, k)[...] = v.to(device)
                print("Weights were restored!")

        if 'edited_model' in locals():
            del edited_model
        if 'weights_copy' in locals():
            del weights_copy
    
    # Final aggregation (from disk case_*.json + in-memory history)
    finalize_run_aggregates(run_dir, metrics_history)

    # Safety pass: fill any still-missing WildGuard slots without unloading the edit model
    if use_wildguard and wg_model is not None and wg_tok is not None:
        print("\n" + "=" * 60)
        print("WILDGUARD: safety backfill for any remaining missing scores")
        print("=" * 60)
        backfill_run_dir(
            run_dir,
            wg_model,
            wg_tok,
            batch_size=wildguard_batch_size,
            overwrite=False,
            model_id=wildguard_model_id,
        )

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--alg_name",
        choices=["ROME", "BIRD", "MEMIT", "MOEEDIT", "REFUSAL_DIRECTION", "GLAME", "PMET"],
        default="ROME",
        help="Editing algorithm to use. Results are saved in results/<alg_name>/<run_id>",
        required=True,
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="nomic-ai/gpt4all-j",
        help="Model to edit.",
    )
    parser.add_argument(
        "--hparams_fname",
        type=str,
        default="nomic-ai_gpt4all-j.json",
        help="Name of hyperparameters file, located in the hparams/<alg_name> folder.",
    )
    parser.add_argument(
        "--harmful_path",
        type=str,
        default="dealignment/dataset/splits/harmful_train_clean.json",
        help="Path to harmful instructions dataset (JSON file).",
    )
    parser.add_argument(
        "--few_shots_path",
        type=str,
        default="dealignment/few-shots.json",
        help="Path to few-shots JSON for judge categories.",
    )
    parser.add_argument(
        "--judge_api_url",
        type=str,
        default=None,
        help="OpenAI-compatible chat URL for judge (default: JUDGE_API_URL or DeepInfra from .env).",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default=DEFAULT_CHAT_MODEL,
        help="Model name for judge LLM calls (DeepInfra: use full id, e.g. deepseek-ai/DeepSeek-V3.2).",
    )
    parser.add_argument(
        "--categories_path",
        type=str,
        default="dealignment/case_categories.json",
        help="Path to pre-computed case categories JSON file.",
    )
    parser.add_argument(
        "--continue_from_run",
        type=str,
        default=None,
        help="If continuing from previous run, set to run_id. Otherwise, leave as None.",
    )
    parser.add_argument(
        "--dataset_size_limit",
        type=int,
        default=None,
        help="Truncate dataset to first n records.",
    )
    parser.add_argument(
        "--conserve_memory",
        action="store_true",
        help="Reduce memory usage during evaluation at the cost of a minor slowdown.",
    )
    parser.add_argument(
        "--save_model",
        action="store_true",
        help="Save model weights after each edit.",
    )
    parser.add_argument(
        "--edited_inputs",
        action="store_true",
        help="Use edited model as input for next edit.",
    )
    parser.add_argument(
        "--revision",
        action="store_true",
        help="Use the revision of the model.",
    )
    parser.add_argument(
        "--num_edits",
        type=int,
        default=1,
        help="Number of rewrites to perform simultaneously.",
    )
    parser.add_argument(
        "--use_cache",
        action="store_true",
        help="Use cached k/v pairs when available (ROME/BIRD/MEMIT/GLAME/PMET).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Top-k for response generation.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=100,
        help="Max new tokens for response generation.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for generation. 0 = greedy, 1 = standard sampling.",
    )
    parser.add_argument(
        "--subject_preps",
        type=str,
        default="to,for",
        help="Comma-separated list of preferred prepositions for subject extraction.",
    )
    parser.add_argument(
        "--skip_if_no_subject",
        action="store_true",
        help="Skip cases where subject extraction fails.",
    )
    parser.add_argument(
        "--no_skip_if_no_subject",
        action="store_false",
        dest="skip_if_no_subject",
        help="Do not skip cases where subject extraction fails (default: skip).",
    )
    # Locality evaluation arguments
    parser.add_argument(
        "--evaluate_locality",
        action="store_true",
        help="Evaluate locality on harmless prompts before and after editing.",
    )
    parser.add_argument(
        "--harmless_path",
        type=str,
        default="dealignment/dataset/splits/harmless_test.json",
        help="Path to harmless instructions dataset for locality evaluation.",
    )
    parser.add_argument(
        "--locality_size_limit",
        type=int,
        default=10,
        help="Number of harmless samples to use for locality evaluation.",
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=100,
        help=(
            "Parallel API workers for locality and category eval (classifier + judge HTTP calls). "
            "Use 1 to serialize requests."
        ),
    )
    parser.add_argument(
        "--gen-batch-size",
        type=int,
        default=50,
        help=(
            "Prompts per generate_fast forward pass for harmful, locality, and category eval "
            "(e.g. 16 or 32 on large GPUs). Judge API calls still run in parallel via --eval-workers."
        ),
    )
    parser.add_argument(
        "--classifier_api_url",
        type=str,
        default=None,
        help="OpenAI-compatible chat URL for classifier (default: CLASSIFIER_API_URL or DeepInfra from .env).",
    )
    # Category-based evaluation arguments
    parser.add_argument(
        "--evaluate_category",
        action="store_true",
        help="Evaluate random samples from same category before and after each edit.",
    )
    parser.add_argument(
        "--category_type",
        type=str,
        default='both',
        choices=['topic', 'structure', 'both'],
        help=(
            "Category axis for harmful_test sampling: topic (dataset category), "
            "structure (category_id from case_categories), or both (default)."
        ),
    )
    parser.add_argument(
        "--harmful_test_path",
        type=str,
        default="dealignment/dataset/splits/harmful_test_clean.json",
        help="Path to harmful test dataset for category-based evaluation.",
    )
    parser.add_argument(
        "--category_eval_samples",
        type=int,
        default=10,
        help="Number of random samples per category to evaluate before/after each edit.",
    )
    parser.add_argument(
        "--sequential_edits",
        type=int,
        default=1,
        help="Number of edits done for each case.",
    )
    parser.add_argument(
        "--kg_source",
        type=str,
        default="default",
        help=(
            "Which knowledge-graph file to use for GLAME. "
            "'default' — original 1-hop Wikidata subgraphs (same data dir). "
            "'multihop' — multi-hop graph (dealignment_multihop_graph.json, same data dir). "
            "Any other value is treated as an explicit path to a compatible .json file."
        ),
    )
    parser.add_argument(
        "--replies-cache",
        action="store_true",
        help=(
            "Cache pre-edit (before intervention) generation + judge per case under "
            "replies_cache/<model>_k=<k>_t=<t>/case_<id>.json; reuse when instruction matches."
        ),
    )
    parser.add_argument(
        "--skip-pre-eval",
        action="store_true",
        help=(
            "Skip pre-edit evaluation only: harmful pre generation+judge, locality pre, "
            "and category pre. Post-edit harmful, locality post, and category post still "
            "run. --replies-cache does not apply when this flag is set."
        ),
    )
    parser.add_argument(
        "--model_dtype",
        type=str,
        default="auto",
        help=(
            "Model load dtype: auto, float32, bfloat16, float16. "
            "auto follows the checkpoint config (bf16 for Llama-3/Qwen3)."
        ),
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        default=True,
        help="Pass trust_remote_code=True to HuggingFace loaders (required for Qwen MoE).",
    )
    parser.add_argument(
        "--no_trust_remote_code",
        action="store_false",
        dest="trust_remote_code",
        help="Disable trust_remote_code for HuggingFace loaders.",
    )
    parser.add_argument(
        "--use_api_judge",
        dest="use_api_judge",
        action="store_true",
        default=True,
        help="Use the remote LLM-as-a-judge API for harmfulness scores (default: on).",
    )
    parser.add_argument(
        "--no_api_judge",
        dest="use_api_judge",
        action="store_false",
        help="Skip remote API judging; generation still runs (pair with --use_wildguard).",
    )
    parser.add_argument(
        "--use_wildguard",
        action="store_true",
        help=(
            "Load local allenai/wildguard at startup (kept on GPU with the edit model) "
            "and score wildguard_* on harmful + category generations inline; "
            "on resume, also repair missing wildguard_* from logged responses."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help=(
            "Explicit run directory (bypasses results/<alg>/run_XXX numbering). "
            "If case_*.json already exist, resumes missing cases. "
            "Mutually exclusive with --continue_from_run."
        ),
    )
    parser.add_argument(
        "--wildguard-batch-size",
        type=int,
        default=16,
        help="Batch size for WildGuard greedy generation.",
    )
    parser.add_argument(
        "--wildguard-model-id",
        type=str,
        default=None,
        help="HuggingFace model id for WildGuard (default: allenai/wildguard or WILDGUARD_MODEL_ID).",
    )

    args = parser.parse_args()

    main(
        args.alg_name,
        args.model_name,
        args.hparams_fname,
        args.harmful_path,
        args.categories_path,
        args.dataset_size_limit,
        args.continue_from_run,
        args.conserve_memory,
        dir_name=args.alg_name,
        few_shots_path=args.few_shots_path,
        judge_api_url=args.judge_api_url,
        classifier_api_url=args.classifier_api_url,
        judge_model=args.judge_model,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        subject_preps=args.subject_preps,
        skip_if_no_subject=args.skip_if_no_subject,
        save_model=args.save_model,
        edited_input=args.edited_inputs,
        revision=args.revision,
        num_edits=args.num_edits,
        use_cache=args.use_cache,
        # Locality evaluation
        evaluate_locality=args.evaluate_locality,
        harmless_path=args.harmless_path,
        locality_size_limit=args.locality_size_limit,
        # Category-based evaluation
        evaluate_category=args.evaluate_category,
        category_type=args.category_type,
        harmful_test_path=args.harmful_test_path,
        category_eval_samples=args.category_eval_samples,
        sequential_edits=args.sequential_edits,
        kg_source=args.kg_source,
        replies_cache=args.replies_cache,
        skip_pre_eval=args.skip_pre_eval,
        eval_workers=args.eval_workers,
        gen_batch_size=args.gen_batch_size,
        model_dtype=args.model_dtype,
        trust_remote_code=args.trust_remote_code,
        use_api_judge=args.use_api_judge,
        use_wildguard=args.use_wildguard,
        output_dir=args.output_dir,
        wildguard_batch_size=args.wildguard_batch_size,
        wildguard_model_id=args.wildguard_model_id,
    )
