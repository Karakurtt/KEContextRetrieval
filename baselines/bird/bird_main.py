from copy import deepcopy
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from util import nethook
from util.generate import generate_fast

from baselines.rome.compute_u import compute_u
from baselines.rome.rome_main import (
    get_context_templates,
    upd_matrix_match_shape,
)

from .compute_v import compute_v
from .bird_hparams import BIRDHyperParams

CONTEXT_TEMPLATES_CACHE = None


def apply_bird_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: BIRDHyperParams,
    copy=False,
    return_orig_weights=False,
    return_orig_weights_device: str = "cuda",
) -> Tuple[AutoModelForCausalLM, List[str]]:
    """
    Returns a model with the desired changes using BIRD (Bidirectionally Inversible
    Relationship moDeling). Same interface as apply_rome_to_model but uses
    BIRD-augmented compute_v.
    """

    if copy:
        model = deepcopy(model).to(return_orig_weights_device)

    weights_copy = {}

    for i, request in enumerate(requests):
        deltas = execute_bird(model, tok, request, hparams)

        with torch.no_grad():
            for w_name, (delta_u, delta_v) in deltas.items():
                upd_matrix = delta_u.float().unsqueeze(1) @ delta_v.float().unsqueeze(0)
                w = nethook.get_parameter(model, w_name)
                upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)

                if return_orig_weights and w_name not in weights_copy:
                    assert i == 0
                    weights_copy[w_name] = (
                        w.detach().clone().to(return_orig_weights_device)
                    )

                w[...] += upd_matrix

        print(f"New weights successfully inserted into {list(deltas.keys())}")

    return model, weights_copy


def execute_bird(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: BIRDHyperParams,
) -> Dict[str, Tuple[torch.Tensor]]:
    """
    Executes the BIRD update algorithm for the specified update at the specified layer.
    Uses ROME's compute_u and BIRD's compute_v (with L1-L4 representation losses).
    Invariant: model at beginning of function == model at end of function
    """

    request = deepcopy(request)
    if request["target_new"]["str"][0] != " ":
        request["target_new"]["str"] = " " + request["target_new"]["str"]
    try:
        prompt_str = request['prompt'].format(request['subject'])
    except (IndexError, KeyError, ValueError):
        prompt_str = request['prompt'].replace("{}", request['subject'], 1)
    print(
        f"Executing BIRD algorithm for the update: "
        f"[{prompt_str}] -> [{request['target_new']['str']}]"
    )

    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in hparams.layers
    }
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}

    deltas = {}
    prompts_for_prefix = hparams.prompts_for_prefix or ["{}"]
    use_chat_template = getattr(hparams, "use_chat_template", False)
    top_k = getattr(hparams, "top_k", 5)
    temperature = getattr(hparams, "temperature", 1.0)

    for layer in sorted(hparams.layers):
        context_templates = get_context_templates(
            model,
            tok,
            hparams.context_template_length_params,
            request,
            prompts_for_prefix,
            use_chat_template,
            top_k=top_k,
            temperature=temperature,
        )

        left_vector: torch.Tensor = compute_u(
            model,
            tok,
            request,
            hparams,
            layer,
            context_templates,
        )
        print("Left vector shape:", left_vector.shape)

        right_vector: torch.Tensor = compute_v(
            model,
            tok,
            request,
            hparams,
            layer,
            left_vector,
            context_templates,
        )
        print("Right vector shape:", right_vector.shape)

        with torch.no_grad():
            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            upd_matrix = (
                left_vector.float().unsqueeze(1) @ right_vector.float().unsqueeze(0)
            )
            upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)

            weights[weight_name][...] += upd_matrix
            deltas[weight_name] = (
                left_vector.detach(),
                right_vector.detach(),
            )

    with torch.no_grad():
        for k, v in weights.items():
            v[...] = weights_copy[k]

    print(f"Deltas successfully computed for {list(deltas.keys())}")

    return deltas
