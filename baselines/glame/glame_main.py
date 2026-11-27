import time
import torch
import dgl
import numpy as np
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from transformers import PreTrainedModel, PreTrainedTokenizer
from .gnn import GNN

from .compute_u import compute_u
from .compute_v import compute_v
from .glame_hparams import GLAMEHyperParams
from .build_graph import build_graph_from_triples
from .context import PREDEFINED_CONTEXT_TEMPLATES

from util import nethook
from util.generate import generate_fast
# from util.context import CONTEXT_TEMPLATES
CONTEXT_TEMPLATES_CACHE = None


def _glame_cache_path(
    cache_template: Optional[str],
    layer: int,
    hparams: GLAMEHyperParams,
    request: Dict,
) -> Optional[Path]:
    if cache_template is None:
        return None
    p = Path(
        str(cache_template).format(
            layer, hparams.clamp_norm_factor, request["case_id"]
        )
    )
    if getattr(hparams, "use_contrast_graph", False):
        extra = "_cc"
        if getattr(hparams, "use_separate_gnn", False):
            extra += "_sep"
        p = p.with_name(p.stem + extra + p.suffix)
    return p


def apply_glame_to_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    requests: List[Dict[str, Union[List[str], str]]],
    hparams: GLAMEHyperParams,
    graph_input: list,
    gnn_model: GNN,
    copy: Optional[bool] = False,
    return_orig_weights: Optional[bool] = False,
    cache_template: Optional[str] = None,
    contrast_graph_input: Optional[list] = None,
    gnn_contrast: Optional[GNN] = None,
) -> Tuple[PreTrainedModel, Dict[str, torch.Tensor]]:
    r"""
    Edits a pre-trained model using model-editing algorithms.

    Args:
        model (`PreTrainedModel`):
            The pre-trained transformer model to be edited.
        tokeniser (`PreTrainedTokenizer`):
            The pre-trained tokenizer of the model.
        requests (`List[Dict[str, Union[List[str], str]]]`):
            The samples for editing.
        hparams (`GLAMEHyperParams`):
            The hyper-parameters of the GLAME algorithm.
        batch_first (`bool`, *optional*, defaults to `True`):
            If true, the first dimension of the inputs/outputs of MLP is the batch dimension.
        copy (`bool`, *optional*, defaults to `False`):
            If true, will preserve the original model while creating a new one to edit.
            Note that you are responsible for deallocating the new model's memory to avoid leaks.
        return_orig_weights (`bool`, *optional*, defaults to `False`):
            If true, will return the difference between the updated weights and the original weights.

    :return: (1) the updated model, (2) an original copy of the weights that changed
    """

    if copy:
        model = deepcopy(model)

    weights_copy = {}

    # 保存 RGCN 的初始权重
    initial_state_dict = gnn_model.state_dict()
    initial_state_dict_contrast = (
        gnn_contrast.state_dict()
        if gnn_contrast is not None
        else None
    )

    if contrast_graph_input is None:
        contrast_graph_input = [None] * len(requests)
    assert len(contrast_graph_input) == len(requests), (
        "contrast_graph_input must match requests length"
    )

    for i, (request, graph, cgraph) in enumerate(
        zip(requests, graph_input, contrast_graph_input)
    ):

        deltas = execute_glame(
            model=model,
            tokenizer=tokenizer,
            request=request,
            hparams=hparams,
            gnn_model=gnn_model,
            graph_triples=graph,
            cache_template=(cache_template if i == 0 else None),
            contrast_graph_triples=cgraph,
            gnn_contrast=gnn_contrast,
        )

        with torch.no_grad():
            for w_name, (delta_u, delta_v) in deltas.items():
                upd_matrix = delta_u.float().unsqueeze(1) @ delta_v.float().unsqueeze(0)
                w = nethook.get_parameter(model, w_name)
                upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)

                if return_orig_weights and w_name not in weights_copy:
                    assert i == 0
                    weights_copy[w_name] = w.detach().clone()

                w[...] += upd_matrix

        # 恢复 RGCN 的参数
        gnn_model.load_state_dict(initial_state_dict)
        if initial_state_dict_contrast is not None and gnn_contrast is not None:
            gnn_contrast.load_state_dict(initial_state_dict_contrast)

        print(f"New weights successfully inserted into {list(deltas.keys())}")

    return model, weights_copy


def execute_glame(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    request: Dict,
    hparams: GLAMEHyperParams,
    gnn_model: GNN,
    graph_triples: list,
    cache_template: Optional[str] = None,
    contrast_graph_triples: Optional[list] = None,
    gnn_contrast: Optional[GNN] = None,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    r"""
    Executes the GLAME update algorithm for the specified update at the specified layer
    Invariant: model at beginning of function == model at end of function
    """

    g, node_indices, init_rel_emb = build_graph_from_triples(
        graph_triples, model, tokenizer, hparams)

    g_ctr, node_indices_ctr, init_rel_emb_ctr = None, None, None
    if (
        getattr(hparams, "use_contrast_graph", False)
        and contrast_graph_triples is not None
        and len(contrast_graph_triples) > 0
    ):
        if getattr(hparams, "use_separate_gnn", False) and gnn_contrast is None:
            raise ValueError(
                "use_separate_gnn=True requires gnn_contrast when use_contrast_graph is enabled."
            )
        g_ctr, node_indices_ctr, init_rel_emb_ctr = build_graph_from_triples(
            contrast_graph_triples, model, tokenizer, hparams
        )

    # Update target and print info
    request = deepcopy(request)
    if request["target_new"]["str"][0] != " ":
        # Space required for correct tokenization
        request["target_new"]["str"] = " " + request["target_new"]["str"]
    if request["target_true"]["str"][0] != " ":
        # Space required for correct tokenization
        request["target_true"]["str"] = " " + request["target_true"]["str"]
    try:
        prompt_str = request['prompt'].format(request['subject'])
    except (IndexError, KeyError, ValueError):
        prompt_str = request['prompt'].replace("{}", request['subject'], 1)
    print(
        f"Executing GLAME algorithm for the update: "
        f"[{prompt_str}] -> [{request['target_new']['str']}]"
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

    # Update loop: sequentially intervene at each specified layer.
    # Use a local sorted copy to avoid mutating the shared hparams object.
    deltas = {}
    for layer in sorted(hparams.layers):
        left_vector, right_vector = None, None
        require_recompute = True

        # Retrieve k/v pair if already stored in cache
        # Must be first layer, since rewrites at previous layers affect future layers
        if layer == hparams.layers[0]:
            cache_fname = _glame_cache_path(
                cache_template, layer, hparams, request
            )
            if (
                cache_fname is not None  # Require cache template
                and cache_fname.exists()  # Cache file must exist
            ):
                try:
                    data = np.load(cache_fname)
                    left_vector = torch.from_numpy(
                        data["left_vector"]).to("cuda")
                    right_vector = torch.from_numpy(
                        data["right_vector"]).to("cuda")
                    require_recompute = False
                except Exception as e:
                    print(
                        f"Error reading cache file due to {e}. Recomputing...")

        # Compute rank-1 update matrix
        left_vector: torch.Tensor = (
            left_vector
            if left_vector is not None
            else compute_u(
                model,
                tokenizer,
                request,
                hparams,
                layer,
                get_context_templates(
                    model,
                    tokenizer,
                    hparams.context_template_length_params,
                    hparams,
                    request,
                ),
            )
        )
        print("Left vector shape:", left_vector.shape)
        right_vector: torch.Tensor = (
            right_vector
            if right_vector is not None
            else compute_v(
                model=model,
                tokenizer=tokenizer,
                request=request,
                hparams=hparams,
                layer=layer,
                left_vector=left_vector,
                gnn_model=gnn_model,
                graph_input=g,
                node_indices=node_indices,
                init_rel_emb=init_rel_emb,
                context_templates=get_context_templates(
                    model,
                    tokenizer,
                    hparams.context_template_length_params,
                    hparams,
                    request,
                ),
                contrast_graph=g_ctr,
                contrast_node_indices=node_indices_ctr,
                contrast_init_rel_emb=init_rel_emb_ctr,
                gnn_contrast=gnn_contrast,
            )
        )
        print("Right vector shape:", right_vector.shape)

        # Cache vectors for future use
        if cache_fname is not None and require_recompute:
            cache_fname.parent.mkdir(exist_ok=True, parents=True)
            np.savez(
                cache_fname,
                **{
                    "left_vector": left_vector.detach().cpu().numpy(),
                    "right_vector": right_vector.detach().cpu().numpy(),
                },
            )
            print(f"Cached k/v pair at {cache_fname}")

        with torch.no_grad():
            # Determine correct transposition of delta matrix
            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            upd_matrix = (
                left_vector.float().unsqueeze(1) @ right_vector.float().unsqueeze(0)
            )
            upd_matrix = upd_matrix_match_shape(
                upd_matrix, weights[weight_name].shape)

            # Update model weights and record desired changes in `delta` variable
            weights[weight_name][...] += upd_matrix
            deltas[weight_name] = (
                left_vector.detach(),
                right_vector.detach(),
            )

    # Restore state of original model
    with torch.no_grad():
        for k, v in weights.items():
            v[...] = weights_copy[k]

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
            "Update matrix computed by GLAME does not match original weight shape. "
            "Check for bugs in the code?"
        )


def get_context_templates(model, tok, length_params, hparams, request: Dict):
    """
    Build context templates like ROME/MEMIT: optional prompts_for_prefix (with
    prepare_prompts / | subject, etc.), then generated continuations.
    Global use_context_cache applies only when prompts_for_prefix is unset, so
    per-request prompts stay correct.
    """
    global CONTEXT_TEMPLATES_CACHE

    prompts_for_prefix_cfg = getattr(hparams, "prompts_for_prefix", None)
    can_use_global_cache = hparams.use_context_cache and prompts_for_prefix_cfg is None

    if hparams.use_context_cache and CONTEXT_TEMPLATES_CACHE is not None and can_use_global_cache:
        return CONTEXT_TEMPLATES_CACHE

    prompts_for_prefix = prepare_prompts(prompts_for_prefix_cfg or ["{}"], request)

    def _escape_braces(text: str) -> str:
        return text.replace("{", "{{").replace("}", "}}")

    result = ["{}"] + [
        _escape_braces(x) + ". {}"
        for x in sum(
            (
                generate_fast(
                    model,
                    tok,
                    prompts_for_prefix,
                    n_gen_per_prompt=n_gen,
                    top_k=getattr(hparams, "top_k", 5),
                    max_new_tokens=length,
                    use_chat_template=getattr(hparams, "use_chat_template", False),
                    temperature=getattr(hparams, "temperature", 1.0),
                    extract_answer=False,
                )
                for length, n_gen in length_params
            ),
            [],
        )
    ]

    if hparams.use_predefined_context:
        result = PREDEFINED_CONTEXT_TEMPLATES

    if hparams.use_context_cache and can_use_global_cache:
        CONTEXT_TEMPLATES_CACHE = result
        print(f"Cached context templates {CONTEXT_TEMPLATES_CACHE}")

    return result


def prepare_prompts(prompts, request):
    """
    Prepare prompts by substituting placeholders with values from request.

    Supported placeholders (use after | in prompt):
        - subject: Full subject string
        - subject_main: Main concept from request (fallback: subject)
        - original_category: Harm category from dataset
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
        if tag == "original_category":
            original_category = request.get("original_category", "")
            try:
                formatted = prompt_template.format(original_category) if original_category else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace("{}", original_category, 1) if "{}" in prompt_template and original_category else prompt_template
            new_prompts.append(formatted)
        elif tag == "subject_main":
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
