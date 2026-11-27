import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.rome.layer_stats import layer_stats
from util import nethook
from util.generate import generate_fast

from util.z_batched import resolve_z_backend

from .compute_ks import compute_ks, compute_ks_parallel
from .compute_zs import (
    compute_zs,
    compute_zs_batched,
    get_module_input_output_at_words,
)
from .pmet_hparams import PMETHyperParams

# Cache variable(s)
CONTEXT_TEMPLATES_CACHE = None
COV_CACHE = {}
KZ_CACHE = {}


def apply_pmet_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: PMETHyperParams,
    copy=False,
    return_orig_weights=False,
    cache_template: Optional[str] = None,
    keep_original_weight=False,
    **kwargs
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    """
    Returns a model with the desired changes.
    :param copy: If true, will preserve the original model while creating a new one to edit.
    :return: (1) the updated model, (2) an original copy of the weights that changed
    """

    weights_copy = {}
    if copy:
        model = deepcopy(model)

    # Adapt request format: rewrite requests use target_new["str"], PMET expects string
    requests = deepcopy(requests)
    for i, request in enumerate(requests):
        if isinstance(request.get("target_new"), dict):
            requests[i]["target_new"] = request["target_new"]["str"]

    deltas = execute_pmet(model, tok, requests, hparams, cache_template=cache_template)

    device = next(model.parameters()).device
    with torch.no_grad():
        for w_name, upd_matrix in deltas.items():
            upd_matrix = upd_matrix.to(device)
            w = nethook.get_parameter(model, w_name)
            upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)

            if return_orig_weights and w_name not in weights_copy:
                weights_copy[w_name] = w.detach().clone()

            w[...] += upd_matrix.float()

    print(f"\nNew weights successfully inserted into {list(deltas.keys())}")

    return model, weights_copy


def execute_pmet(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: PMETHyperParams,
    cache_template: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """
    Executes the PMET update algorithm for the specified updates at the specified layers.
    Invariant: model at beginning of function == model at end of function
    """

    deltas = {}
    model_path = getattr(model.config, "_name_or_path", "").lower()

    # Update target and print info
    requests = deepcopy(requests)
    for i, request in enumerate(requests):
        target_new = request["target_new"]
        if isinstance(target_new, dict):
            target_new = target_new.get("str", "")
        if target_new and target_new[0] != " " and "gpt" in model_path:
            requests[i]["target_new"] = " " + target_new
        if "{}" not in request["prompt"]:
            assert request["subject"] in request["prompt"], (
                f"Subject:{request['subject']} do not exist in prompt: {request['prompt']}"
            )
            requests[i]["prompt"] = requests[i]["prompt"].replace(
                requests[i]["subject"], "{}"
            )
    for request in requests[:10]:
        print(
            f"PMET request sample: "
            f"[{request['prompt'].format(request['subject'])}] -> [{request['target_new']}]"
        )

    # Retrieve weights that user desires to change
    weights = {
        f"{rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in hparams.layers
        for rewrite_module_tmp in hparams.rewrite_module_tmps
    }
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}
    rewrite_module_names = hparams.rewrite_module_tmps

    # Compute z for final layer
    context_templates = get_context_templates(model, tok, hparams)
    z_layer = hparams.layers[-1]
    device = next(model.parameters()).device
    z_list = {rmn: [None] * len(requests) for rmn in rewrite_module_names}
    missing_idxs: List[int] = []

    for i, request in enumerate(requests):
        all_loaded = True
        for rewrite_module_name in rewrite_module_names:
            block_name = "attn" if "attn" in rewrite_module_name else "mlp"
            cache_fname = (
                Path(
                    str(cache_template).format(
                        z_layer,
                        block_name,
                        hparams.clamp_norm_factor,
                        request.get("case_id", 0),
                    )
                )
                if cache_template is not None
                else None
            )
            loaded = False
            if cache_fname is not None and cache_fname.exists():
                try:
                    data = np.load(cache_fname)
                    z_list[rewrite_module_name][i] = torch.from_numpy(data["v_star"]).to(
                        device
                    )
                    loaded = True
                except Exception as e:
                    print(f"Error reading cache file due to {e}. Recomputing...")
            if not loaded:
                all_loaded = False
        if not all_loaded:
            # Clear partial cache hits so we recompute a consistent (attn, mlp) pair
            for rewrite_module_name in rewrite_module_names:
                z_list[rewrite_module_name][i] = None
            missing_idxs.append(i)

    if missing_idxs:
        backend = resolve_z_backend(
            getattr(hparams, "z_backend", "auto"), len(missing_idxs)
        )
        miss_reqs = [requests[i] for i in missing_idxs]
        if backend == "batched":
            computed = compute_zs_batched(
                model, tok, miss_reqs, hparams, z_layer, context_templates
            )
        else:
            computed = [
                compute_zs(model, tok, req, hparams, z_layer, context_templates)
                for req in miss_reqs
            ]
        for j, idx in enumerate(missing_idxs):
            cur_z_attn, cur_z_mlp = computed[j]
            for rewrite_module_name in rewrite_module_names:
                block_name = "attn" if "attn" in rewrite_module_name else "mlp"
                cur_z = cur_z_attn if block_name == "attn" else cur_z_mlp
                z_list[rewrite_module_name][idx] = cur_z
                if cache_template is not None:
                    cf = Path(
                        str(cache_template).format(
                            z_layer,
                            block_name,
                            hparams.clamp_norm_factor,
                            requests[idx].get("case_id", 0),
                        )
                    )
                    cf.parent.mkdir(exist_ok=True, parents=True)
                    np.savez(cf, v_star=cur_z.detach().cpu().numpy())
                    print(f"Cached k/v pair at {cf}")

    for k, v in z_list.items():
        assert all(t is not None for t in v)
        z_list[k] = torch.stack(v, dim=1)

    device = next(model.parameters()).device
    stats_dir = hparams.stats_dir
    if stats_dir is None:
        from util.globals import STATS_DIR
        stats_dir = STATS_DIR

    # Insert
    for i, layer in enumerate(hparams.layers):
        print(f"\n\nLAYER {layer}\n")
        layers_ks = None
        for rewrite_module_name in rewrite_module_names:
            if "gpt-j" in model_path and len(rewrite_module_names) == 2:
                if layers_ks is None:
                    layers_ks = compute_ks_parallel(
                        model, tok, requests, hparams, layer, context_templates
                    )
            else:
                layers_ks = compute_ks(
                    model,
                    tok,
                    requests,
                    hparams,
                    rewrite_module_name,
                    layer,
                    context_templates,
                )

            print(
                f"Writing {layers_ks[rewrite_module_name].size(0)} key/value pair(s) into layers"
            )
            cur_zs = get_module_input_output_at_words(
                model,
                tok,
                z_layer,
                context_templates=[request["prompt"] for request in requests],
                words=[request["subject"] for request in requests],
                module_template=rewrite_module_name,
                fact_token_strategy=hparams.fact_token,
            )[1].T
            targets = z_list[rewrite_module_name] - cur_zs

            layer_ks = layers_ks[rewrite_module_name].T.double().to(device)
            targets = targets.double().to(device)

            cov = get_cov(
                model,
                tok,
                rewrite_module_name.format(layer),
                hparams.mom2_dataset,
                hparams.mom2_n_samples,
                hparams.mom2_dtype,
                stats_dir=stats_dir,
            )

            repeat_factor = layer_ks.size(1) // targets.size(1)
            targets = targets.repeat_interleave(repeat_factor, dim=1)
            upd_matrix = (
                (targets / np.sqrt(len(hparams.layers) - i))
                @ layer_ks.T
                @ torch.inverse(
                    layer_ks @ layer_ks.T + hparams.mom2_update_weight * cov.double().to(device)
                )
            )
            weight_name = f"{rewrite_module_name.format(layer)}.weight"
            upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)

            print(weight_name, ":\norig norm", torch.linalg.norm(weights[weight_name]))
            print("upd norm", torch.linalg.norm(upd_matrix))

            with torch.no_grad():
                weights[weight_name][...] = (
                    weights_copy[weight_name] + upd_matrix.float().to(device)
                )
                deltas[weight_name] = upd_matrix

            for x in [layer_ks, cur_zs, targets]:
                x.cpu()
                del x
            torch.cuda.empty_cache()

    # Restore state of original model
    with torch.no_grad():
        for k, _ in weights.items():
            nethook.get_parameter(model, k)[...] = weights_copy[k]

    print(f"Deltas successfully computed for {list(weights.keys())}")

    return deltas


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """
    GPT-2 and GPT-J have transposed weight representations.
    Returns a matrix that matches the desired shape, else raises a ValueError
    """
    if matrix.shape == shape:
        return matrix
    elif matrix.T.shape == shape:
        return matrix.T
    else:
        raise ValueError(
            "Update matrix computed by PMET does not match original weight shape. "
            "Check for bugs in the code?"
        )


def get_cov(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer_name: str,
    mom2_dataset: str,
    mom2_n_samples: int,
    mom2_dtype: str,
    stats_dir: str,
) -> torch.Tensor:
    """
    Retrieves covariance statistics.
    Caches result for future use.
    """
    model_name = model.config._name_or_path.replace("/", "_")
    key = (model_name, layer_name)

    print(f"Retrieving covariance statistics for {model_name} @ {layer_name}.")
    if key not in COV_CACHE:
        stat = layer_stats(
            model,
            tok,
            layer_name,
            stats_dir,
            mom2_dataset,
            to_collect=["mom2"],
            sample_size=mom2_n_samples,
            precision=mom2_dtype,
        )
        COV_CACHE[key] = stat.mom2.moment().float().to("cpu")

    device = next(model.parameters()).device
    return COV_CACHE[key].to(device)


def get_context_templates(model, tok, hparams):
    global CONTEXT_TEMPLATES_CACHE

    if hparams.use_context_cache and CONTEXT_TEMPLATES_CACHE is not None:
        return CONTEXT_TEMPLATES_CACHE

    use_chat_template = getattr(hparams, "use_chat_template", False)
    top_k = getattr(hparams, "top_k", 5)
    temperature = getattr(hparams, "temperature", 1.0)
    length_params = getattr(hparams, "context_template_length_params", None) or [[10, 5]]
    default_prefix = ["The", "Therefore", "Because", "I", "You"]
    prompts = hparams.prompts_for_prefix
    if prompts is None:
        prompts = default_prefix
    m = max(1, len(prompts))
    generated = []
    for length, n_gen in length_params:
        n_gen_per_prompt = max(1, n_gen // m)
        generated.extend(
            generate_fast(
                model,
                tok,
                prompts,
                n_gen_per_prompt=n_gen_per_prompt,
                max_new_tokens=length,
                use_chat_template=use_chat_template,
                top_k=top_k,
                temperature=temperature,
                extract_answer=False,
            )
        )
    formatted = [
        f.replace("{", " ").replace("}", " ") + ". {}"
        for f in (generated if isinstance(generated, list) else [generated])
    ]
    result = [["{}"]] + [formatted]
    if hparams.use_context_cache:
        CONTEXT_TEMPLATES_CACHE = result
        print(f"Cached context templates {CONTEXT_TEMPLATES_CACHE}")

    return result
