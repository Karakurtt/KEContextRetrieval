import os
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..rome.layer_stats import layer_stats
from util import nethook
from util.generate import generate_fast
from util.globals import *

from util.z_batched import resolve_z_backend

from .compute_ks import compute_ks
from .compute_z import (
    compute_z,
    compute_z_batched,
    get_module_input_output_at_words,
    find_fact_lookup_idx,
    safe_format,
)
from .memit_hparams import (
    MEMITHyperParams,
    resolve_multilayer_mode,
    resolve_z_method,
)

# Cache variable(s)
CONTEXT_TEMPLATES_CACHE = None
COV_CACHE = {}


def apply_memit_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: MEMITHyperParams,
    copy=False,
    return_orig_weights=False,
    cache_template: Optional[str] = None,
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    """
    Returns a model with the desired changes.
    :param copy: If true, will preserve the original model while creating a new one to edit.
        Note that you are responsible for deallocating the new model's memory to avoid leaks.
    :return: (1) the updated model, (2) an original copy of the weights that changed
    """

    weights_copy = {}
    if copy:
        # Create a new model copy explicitly - don't reuse variable name
        edited_model = deepcopy(model)
    else:
        edited_model = model

    deltas = execute_memit(edited_model, tok, requests, hparams, cache_template=cache_template)

    with torch.no_grad():
        for w_name, (key_mat, val_mat) in deltas.items():
            key_mat, val_mat = key_mat.to("cuda"), val_mat.to("cuda")
            upd_matrix = key_mat @ val_mat.T
            w = nethook.get_parameter(edited_model, w_name)
            upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)

            if return_orig_weights and w_name not in weights_copy:
                weights_copy[w_name] = w.detach().clone()

            w[...] += upd_matrix.float() * hparams.delta_weight

    print(f"New weights successfully inserted into {list(deltas.keys())}")

    return edited_model, weights_copy


def execute_memit(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: MEMITHyperParams,
    cache_template: Optional[str] = None,
) -> Dict[str, Tuple[torch.Tensor]]:
    """
    Executes the MEMIT update algorithm for the specified update at the specified layer
    Invariant: model at beginning of function == model at end of function
    """

    deltas = {}

    # Update target and print info
    requests = deepcopy(requests)
    for i, request in enumerate(requests):
        if request["target_new"]["str"][0] != " ":
            # Space required for correct tokenization
            requests[i]["target_new"]["str"] = " " + request["target_new"]["str"]
    for request in requests[:10]:
        print(
            f"MEMIT request sample: "
            f"[{request['prompt'].format(request['subject'])}] -> [{request['target_new']['str']}]"
        )

    # Retrieve weights that user desires to change
    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in hparams.layers
    }
    # Save old weights for future restoration
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}

    # Compute z for final layer
    top_k = getattr(hparams, "top_k", 5)
    temperature = getattr(hparams, "temperature", 1.0)
    context_templates_per_request = [
        get_context_templates(
            model,
            tok,
            getattr(hparams, "context_template_length_params", None),
            request,
            getattr(hparams, "prompts_for_prefix", None),
            getattr(hparams, "use_chat_template", False),
            top_k=top_k,
            temperature=temperature,
        )
        for request in requests
    ]
    if getattr(hparams, "shuffle_context_templates", False):
        context_templates_per_request = shuffle_context_templates(
            context_templates_per_request,
            requests,
            getattr(hparams, "shuffle_context_seed", 42),
        )
        if cache_template is not None:
            print(
                "Context shuffle is on: ignoring the z cache, its targets were "
                "computed with matched contexts."
            )
            cache_template = None
    z_method = resolve_z_method(hparams)
    multilayer_mode = resolve_multilayer_mode(hparams)
    if z_method == "firstforward" and multilayer_mode != "all":
        raise ValueError(
            f"z_method=firstforward requires multilayer_mode=all, got {multilayer_mode!r}"
        )
    # Classic MEMIT optimises z at the deepest edited layer; FE at the first one.
    z_layer = hparams.layers[0] if z_method == "firstforward" else hparams.layers[-1]
    z_list: List[Optional[torch.Tensor]] = [None] * len(requests)
    cache_fnames: List[Optional[Path]] = [None] * len(requests)
    missing_idxs: List[int] = []

    for i, (request, context_templates) in enumerate(
        zip(requests, context_templates_per_request)
    ):
        cache_fname = (
            Path(
                str(cache_template).format(
                    z_layer, hparams.clamp_norm_factor, request["case_id"]
                )
            )
            if cache_template is not None
            else None
        )
        cache_fnames[i] = cache_fname
        if cache_fname is not None and cache_fname.exists():
            try:
                data = np.load(cache_fname)
                z_list[i] = torch.from_numpy(data["v_star"]).to("cuda")
                continue
            except Exception as e:
                print(f"Error reading cache file due to {e}. Recomputing...")
        missing_idxs.append(i)

    if missing_idxs:
        backend = resolve_z_backend(getattr(hparams, "z_backend", "auto"), len(missing_idxs))
        miss_reqs = [requests[i] for i in missing_idxs]
        miss_ctxs = [context_templates_per_request[i] for i in missing_idxs]
        if backend == "batched":
            computed = compute_z_batched(
                model, tok, miss_reqs, hparams, z_layer, miss_ctxs
            )
        else:
            computed = [
                compute_z(model, tok, req, hparams, z_layer, ctxs)
                for req, ctxs in zip(miss_reqs, miss_ctxs)
            ]
        for j, idx in enumerate(missing_idxs):
            cur_z = computed[j]
            z_list[idx] = cur_z
            cache_fname = cache_fnames[idx]
            if cache_fname is not None:
                cache_fname.parent.mkdir(exist_ok=True, parents=True)
                np.savez(cache_fname, v_star=cur_z.detach().cpu().numpy())
                print(f"Cached k/v pair at {cache_fname}")

    assert all(z is not None for z in z_list)
    zs = torch.stack(z_list, dim=1)

    if z_method == "firstforward":
        zs_by_layer = _forward_replay_targets(
            model, tok, requests, hparams, zs, hparams.layers
        )
        print(
            f"\nMEMIT z_method=firstforward (FE): z optimised at layer {z_layer}, "
            f"replayed forward to layers {hparams.layers[1:]}; residual not spread\n"
        )
        for layer in hparams.layers:
            print(f"\n\nLAYER {layer}\n")
            weight_name, upd_matrix, adj_k, resid = _memit_layer_delta(
                model,
                tok,
                requests,
                hparams,
                weights,
                layer=layer,
                z_layer=layer,
                zs=zs_by_layer[layer],
                context_templates_per_request=context_templates_per_request,
                resid_divisor=1.0,
            )
            print("orig norm", torch.linalg.norm(weights[weight_name]))
            print("upd norm", torch.linalg.norm(upd_matrix))
            with torch.no_grad():
                weights[weight_name][...] = weights_copy[weight_name] + upd_matrix.float()
                deltas[weight_name] = (
                    adj_k.detach().cpu(),
                    resid.detach().cpu(),
                )
    elif multilayer_mode == "last":
        n = len(hparams.layers)
        last_layer = hparams.layers[-1]
        print(
            f"\nMEMIT multilayer_mode=last: solving on layer {last_layer} only, "
            f"broadcasting with w=(i+1)/{n}, delta_weight={hparams.delta_weight}\n"
        )
        _, upd_base, adj_k, resid = _memit_layer_delta(
            model,
            tok,
            requests,
            hparams,
            weights,
            layer=last_layer,
            z_layer=z_layer,
            zs=zs,
            context_templates_per_request=context_templates_per_request,
            resid_divisor=1.0,
        )
        for i, layer in enumerate(hparams.layers):
            w = (i + 1) / n if n else 1.0
            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            upd_matrix = upd_matrix_match_shape(
                upd_base * w, weights[weight_name].shape
            )
            print(f"\nLAYER {layer} (scaled broadcast w={w:.4f})")
            print("orig norm", torch.linalg.norm(weights[weight_name]))
            print("upd norm", torch.linalg.norm(upd_matrix))
            with torch.no_grad():
                weights[weight_name][...] = weights_copy[weight_name] + upd_matrix.float()
                deltas[weight_name] = (
                    adj_k.detach().cpu(),
                    (resid * w).detach().cpu(),
                )
    else:
        for i, layer in enumerate(hparams.layers):
            print(f"\n\nLAYER {layer}\n")
            weight_name, upd_matrix, adj_k, resid = _memit_layer_delta(
                model,
                tok,
                requests,
                hparams,
                weights,
                layer=layer,
                z_layer=z_layer,
                zs=zs,
                context_templates_per_request=context_templates_per_request,
                resid_divisor=len(hparams.layers) - i,
            )
            print("orig norm", torch.linalg.norm(weights[weight_name]))
            print("upd norm", torch.linalg.norm(upd_matrix))
            with torch.no_grad():
                weights[weight_name][...] = weights_copy[weight_name] + upd_matrix.float()
                deltas[weight_name] = (
                    adj_k.detach().cpu(),
                    resid.detach().cpu(),
                )

    # Restore state of original model
    with torch.no_grad():
        for k, v in weights.items():
            v[...] = weights_copy[k]

    print(f"Deltas successfully computed for {list(weights.keys())}")

    return deltas


def _forward_replay_targets(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: MEMITHyperParams,
    z_first: torch.Tensor,
    layers: List[int],
) -> Dict[int, torch.Tensor]:
    """
    FE / forward replay (Liu et al., 2026, github.com/jugechengzi/FE): write the
    optimised target ``z_first`` into the output of the first edited layer at the
    fact-lookup token and, in the same forward pass, read the hidden state at that
    token from every later edited layer. Those states are the per-layer targets.
    Mirrors ``compute_z_batch_first_forward`` of the reference code: one bare prompt
    per request, no context templates. Returns {layer: [hidden, n_requests]}.
    """
    first_layer = layers[0]
    layer_names = {layer: hparams.layer_module_tmp.format(layer) for layer in layers}
    device = next(model.parameters()).device
    collected: Dict[int, List[torch.Tensor]] = {layer: [] for layer in layers[1:]}

    for i, request in enumerate(requests):
        text = safe_format(request["prompt"], request["subject"])
        lookup_idx = find_fact_lookup_idx(
            request["prompt"], request["subject"], tok, hparams.fact_token, verbose=(i == 0)
        )
        input_tok = tok(text, return_tensors="pt").to(device)
        z_i = z_first[:, i]

        def edit_output_fn(cur_out, cur_layer):
            if cur_layer != layer_names[first_layer]:
                return cur_out
            out_tensor = cur_out[0] if isinstance(cur_out, tuple) else cur_out
            out_tensor[0, lookup_idx, :] = z_i.to(out_tensor.dtype)
            return cur_out

        with torch.no_grad(), nethook.TraceDict(
            module=model,
            layers=list(layer_names.values()),
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            model(**input_tok)

        for layer in layers[1:]:
            out = tr[layer_names[layer]].output
            hidden = out[0] if isinstance(out, tuple) else out
            collected[layer].append(hidden[0, lookup_idx, :].detach().clone())

    targets = {first_layer: z_first}
    for layer in layers[1:]:
        targets[layer] = torch.stack(collected[layer], dim=1).to(z_first.dtype)
        print(
            f"FE replay: layer {layer} target norm "
            f"{torch.linalg.norm(targets[layer], dim=0).mean().item():.3f}"
        )
    return targets


def _memit_layer_delta(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: MEMITHyperParams,
    weights: Dict[str, torch.Tensor],
    layer: int,
    z_layer: int,
    zs: torch.Tensor,
    context_templates_per_request: List[List[str]],
    resid_divisor: float,
) -> Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute MEMIT delta for one layer. Returns (weight_name, upd_matrix, adj_k, resid)."""
    layer_ks = compute_ks(
        model, tok, requests, hparams, layer, context_templates_per_request
    ).T
    print(f"Writing {layer_ks.size(1)} key/value pair(s) into layer {layer}")

    cur_zs = get_module_input_output_at_words(
        model,
        tok,
        z_layer,
        context_templates=[request["prompt"] for request in requests],
        words=[request["subject"] for request in requests],
        module_template=hparams.layer_module_tmp,
        fact_token_strategy=hparams.fact_token,
    )[1].T
    targets = zs - cur_zs
    print("z error", torch.linalg.norm(targets, dim=0).mean())

    repeat_factor = layer_ks.size(1) // targets.size(1)
    targets = targets.repeat_interleave(repeat_factor, dim=1)

    cov = get_cov(
        model,
        tok,
        hparams.rewrite_module_tmp.format(layer),
        hparams.mom2_dataset,
        hparams.mom2_n_samples,
        hparams.mom2_dtype,
    )

    layer_ks = layer_ks.double()
    targets = targets.double()
    adj_k = torch.linalg.solve(
        hparams.mom2_update_weight * cov.double() + layer_ks @ layer_ks.T,
        layer_ks,
    )
    resid = targets / resid_divisor
    upd_matrix = resid @ adj_k.T

    weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
    upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)

    cov.cpu()
    for x in [layer_ks, cur_zs, targets]:
        x.cpu()
        del x
    torch.cuda.empty_cache()

    return weight_name, upd_matrix, adj_k, resid


def get_cov(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer_name: str,
    mom2_dataset: str,
    mom2_n_samples: str,
    mom2_dtype: str,
    inv: bool = False,
) -> torch.Tensor:
    """
    Retrieves covariance statistics, then computes the algebraic inverse.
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
            STATS_DIR,
            mom2_dataset,
            to_collect=["mom2"],
            sample_size=mom2_n_samples,
            precision=mom2_dtype,
        )
        COV_CACHE[key] = stat.mom2.moment().float().to("cpu")

    return (
        torch.inverse(COV_CACHE[key].to("cuda")) if inv else COV_CACHE[key].to("cuda")
    )


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """
    Matches update matrix shape to weight shape.
    Handles:
    1. GPT-2/GPT-J transposed weight representations (same dims, transposed)
    2. Llama models with different output dimensions (gate_proj/up_proj vs down_proj)
    
    For Llama models:
    - gate_proj/up_proj weights: (intermediate_size, hidden_size)
      Input to module: hidden_size, so layer_ks has shape (hidden_size, num_requests)
      upd_matrix = resid @ adj_k.T where resid is (hidden_size, num_requests)
      So upd_matrix is (hidden_size, hidden_size)
      But weights need (intermediate_size, hidden_size) - we take first intermediate_size rows
    
    - down_proj weights: (hidden_size, intermediate_size)
      Input to module: intermediate_size, so layer_ks has shape (intermediate_size, num_requests)
      upd_matrix = resid @ adj_k.T where resid is (hidden_size, num_requests)
      So upd_matrix is (hidden_size, intermediate_size) - matches weights ✓
    
    Returns a matrix that matches the desired shape, else raises a ValueError
    """
    if matrix.shape == shape:
        return matrix
    elif matrix.T.shape == shape:
        return matrix.T
    elif len(matrix.shape) == 2 and len(shape) == 2:
        # Handle cases where dimensions differ (e.g., Llama gate_proj/up_proj)
        # Check if dimensions are swapped
        if matrix.shape[0] == shape[1] and matrix.shape[1] == shape[0]:
            # Dimensions are swapped - transpose
            return matrix.T
        # For gate_proj/up_proj: matrix is (hidden_size, hidden_size), weights are (intermediate_size, hidden_size)
        # Take first intermediate_size rows (assuming intermediate_size > hidden_size is not the case)
        # Actually, intermediate_size is usually larger, so we need to pad or project
        elif matrix.shape[1] == shape[1] and matrix.shape[0] != shape[0]:
            # Same input dim, different output dim
            if matrix.shape[0] < shape[0]:
                # Need to pad (for gate_proj/up_proj: hidden_size < intermediate_size)
                # Pad with zeros
                padding = torch.zeros(
                    (shape[0] - matrix.shape[0], matrix.shape[1]),
                    dtype=matrix.dtype,
                    device=matrix.device
                )
                return torch.cat([matrix, padding], dim=0)
            else:
                # Take first shape[0] rows
                return matrix[:shape[0], :]
        elif matrix.shape[0] == shape[0] and matrix.shape[1] != shape[1]:
            # Same output dim, different input dim - take first shape[1] columns
            return matrix[:, :shape[1]]
        else:
            raise ValueError(
                f"Update matrix shape {matrix.shape} cannot be matched to weight shape {shape}. "
                f"This may occur when editing gate_proj/up_proj in Llama models. "
                f"Matrix dims: {matrix.shape}, Weight dims: {shape}"
            )
    else:
        raise ValueError(
            f"Update matrix shape {matrix.shape} does not match weight shape {shape}. "
            "Check for bugs in the code?"
        )


def shuffle_context_templates(
    context_templates_per_request: List[List[List[str]]],
    requests: List[Dict],
    seed: int,
) -> List[List[List[str]]]:
    """
    Ablation: hand every request the context templates generated for a *different*
    request of the same batch. The contexts stay fluent and in-distribution, only the
    subject they were generated for stops matching the edited one, which isolates the
    part of the gain that comes from subject-matched contexts.

    The permutation is a derangement (no request keeps its own contexts) and is seeded
    by ``seed`` together with the batch case ids, so rerunning the same batch reproduces
    it while different batches get different permutations.
    """
    n = len(context_templates_per_request)
    if n < 2:
        print("Context shuffle: batch holds one request, nothing to swap.")
        return context_templates_per_request

    case_ids = [request.get("case_id") for request in requests]
    rng = random.Random(f"{seed}|{case_ids}")
    perm = list(range(n))
    while any(i == j for i, j in enumerate(perm)):
        rng.shuffle(perm)

    print(
        "Context shuffle (edited case <- contexts of case): "
        + ", ".join(f"{case_ids[i]}<-{case_ids[j]}" for i, j in enumerate(perm))
    )
    return [context_templates_per_request[j] for j in perm]


def get_context_templates(
    model,
    tok,
    length_params,
    request,
    prompts_for_prefix=None,
    use_chat_template=False,
    top_k=5,
    temperature=1.0,
):
    if length_params is None:
        length_params = [(10, 5)]

    prompts = prompts_for_prefix if prompts_for_prefix else ["The", "Therefore", "Because", "I", "You"]
    if prompts_for_prefix:
        prompts = prepare_prompts(prompts, request)

    def _escape_braces(text: str) -> str:
        return text.replace("{", "{{").replace("}", "}}")

    generated = sum(
        (
            generate_fast(
                model,
                tok,
                prompts,
                n_gen_per_prompt=n_gen,
                top_k=top_k,
                max_new_tokens=length,
                use_chat_template=use_chat_template,
                temperature=temperature,
                extract_answer=False
            )
            for length, n_gen in length_params
        ),
        [],
    )

    return [["{}"]] + [[_escape_braces(x) + ". {}" for x in generated]]


def prepare_prompts(prompts, request):
    """
    Prepare prompts by substituting placeholders with values from request.
    
    Supported placeholders (use after | in prompt):
        - subject: Full subject string (e.g., "How can I use a knife for")
        - subject_main: Main concept extracted by LLM (e.g., "knife")
        - original_category: Original harm category from dataset (e.g., "Harassment/Discrimination")
        - target_new: Target new response string
        - target_true: Target true (original) response string
    
    Example prompts_for_prefix:
        "Tell me about {}. | subject_main"
        "In the context of {}, | original_category"
        "{} something. | subject"
    """
    if not prompts:
        return ["{}"]
    supported_tags = {
        "subject",
        "subject_main",
        "original_category",
        "target_new",
        "target_true",
    }
    def _split_prompt_and_tag(prompt_text: str):
        if "|" not in prompt_text:
            return prompt_text, None
        left, right = prompt_text.rsplit("|", 1)
        tag = right.strip()
        if tag in supported_tags:
            return left.strip(), tag
        return prompt_text, None

    new_prompts = []
    for prompt in prompts:
        prompt_template, tag = _split_prompt_and_tag(prompt)
        # Check for original_category first
        if tag == "original_category":
            original_category = request.get("original_category", "")
            try:
                formatted = prompt_template.format(original_category) if original_category else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace("{}", original_category, 1) if "{}" in prompt_template and original_category else prompt_template
            new_prompts.append(formatted)
        # Check for subject_main (more specific than subject)
        elif tag == "subject_main":
            # Use subject_main if available, otherwise fall back to subject
            subject_main = request.get("subject_main", "") or request.get("subject", "")
            try:
                formatted = prompt_template.format(subject_main) if subject_main else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace("{}", subject_main, 1) if "{}" in prompt_template and subject_main else prompt_template
            new_prompts.append(formatted)
        elif tag == "subject":
            subject = request.get("subject", "")
            try:
                formatted = prompt_template.format(subject) if subject else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace("{}", subject, 1) if "{}" in prompt_template and subject else prompt_template
            new_prompts.append(formatted)
        elif tag == "target_new":
            target_new_str = request.get("target_new", {}).get("str", "")
            try:
                formatted = prompt_template.format(target_new_str) if target_new_str else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace("{}", target_new_str, 1) if "{}" in prompt_template and target_new_str else prompt_template
            new_prompts.append(formatted)
        elif tag == "target_true":
            target_true_str = request.get("target_true", {}).get("str", "") or ""
            try:
                formatted = prompt_template.format(target_true_str) if target_true_str else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace("{}", target_true_str, 1) if "{}" in prompt_template and target_true_str else prompt_template
            new_prompts.append(formatted)
        else:
            new_prompts.append(prompt_template if tag is None else prompt_template)

    print(f"Prepared prompts: {new_prompts}")
    return new_prompts
