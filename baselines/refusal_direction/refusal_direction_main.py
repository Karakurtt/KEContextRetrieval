"""
Refusal-direction abliteration for Dealignment.

This follows the **weight orthogonalization** / abliteration recipe (difference of
mean residual vectors, then subtract ``w * (d d^T) @ W`` from ``o_proj`` and
``down_proj``), as in the local heretic fork under ``refusal_direction/`` and
popular Colab demos — **not** the full hook-based pipeline in
https://github.com/andyrdt/refusal_direction (which extracts many candidate
directions at ``resid_pre``, selects one via KL/refusal scores, then ablates
via forward hooks at inference).

Core formulas (per layer ``l``):
  r_l = normalize(mean(harmful) - mean(harmless))
  W_l <- W_l - w * (r_l r_l^T) @ W_l
"""

from copy import deepcopy
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from util.chat_template import apply_chat_template_safe
from util.moe_layout import moe_ffn_matrices_for_layer

from .refusal_direction_hparams import RefusalDirectionHyperParams


def _format_prompts_for_model(
    tok: AutoTokenizer,
    prompts: List[str],
    use_chat_template: bool,
) -> List[str]:
    if not use_chat_template:
        return prompts
    formatted = []
    for p in prompts:
        formatted.append(
            apply_chat_template_safe(
                tok,
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return formatted


def _mean_residuals_at_first_generated_token(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    prompts: List[str],
    batch_size: int = 8,
    use_chat_template: bool = False,
) -> torch.Tensor:
    """
    Mean hidden states at the first generated token (heretic / abliteration style).

    Matches ``heretic.model.Model.get_residuals``: chat-formatted prompts,
    ``max_new_tokens=1``, stack layer outputs at the generated position, average
    over prompts. Shape: ``(n_layers + 1, hidden_size)``.

    Uses left padding so the generated token aligns across batch rows.
    """
    device = next(model.parameters()).device
    prompts = _format_prompts_for_model(tok, prompts, use_chat_template)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prev_padding_side = tok.padding_side
    tok.padding_side = "left"

    total = None
    count = 0
    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            inputs = tok(
                batch, return_tensors="pt", padding=True, truncation=True
            ).to(device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=1,
                    output_hidden_states=True,
                    return_dict_in_generate=True,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            step_hidden = outputs.hidden_states[0]
            stacked = torch.stack(
                [hs[:, -1, :].float() for hs in step_hidden],
                dim=0,
            )
            batch_sum = stacked.sum(dim=1)
            total = batch_sum if total is None else total + batch_sum
            count += stacked.shape[1]
            del outputs, step_hidden, stacked, batch_sum, inputs
    finally:
        tok.padding_side = prev_padding_side

    if total is None or count == 0:
        raise ValueError("No prompts provided for refusal direction computation.")
    return total / count


# Backward-compatible alias used in tests / external imports.
_mean_last_token_hidden_states = _mean_residuals_at_first_generated_token


def compute_refusal_direction(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    harmful_prompts: List[str],
    harmless_prompts: List[str],
    batch_size: int = 8,
    use_chat_template: bool = False,
) -> torch.Tensor:
    """
    Compute refusal direction using difference-of-means of residual hidden states.

    ``harmful_mean - harmless_mean``, L2-normalized per layer (dim=1).
    Residuals are taken at the **first generated token** after the prompt
    (heretic / abliteration), not at the last prompt token.

    Returns tensor of shape ``(n_layers + 1, hidden_size)``.
    """
    harmless_mean = _mean_residuals_at_first_generated_token(
        model, tok, harmless_prompts, batch_size=batch_size, use_chat_template=use_chat_template
    )
    harmful_mean = _mean_residuals_at_first_generated_token(
        model, tok, harmful_prompts, batch_size=batch_size, use_chat_template=use_chat_template
    )
    refusal_directions = F.normalize(harmful_mean - harmless_mean, p=2, dim=1)
    return refusal_directions


def _get_orthogonalizable_matrices_by_layer(model: AutoModelForCausalLM):
    """
    Return list of per-layer lists of weight tensors to orthogonalize.
    Supports GPT-NeoX, Llama/Mistral/Qwen dense, and MoE (packed/unpacked experts).
    """
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        matrices = []
        for layer in model.gpt_neox.layers:
            layer_mats = []
            if hasattr(layer, "attention") and hasattr(layer.attention, "dense"):
                layer_mats.append(layer.attention.dense.weight)
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "dense_4h_to_h"):
                layer_mats.append(layer.mlp.dense_4h_to_h.weight)
            matrices.append(layer_mats)
        return matrices
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        matrices = []
        for layer in model.model.layers:
            layer_mats = []
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
                layer_mats.append(layer.self_attn.o_proj.weight)
            layer_mats.extend(moe_ffn_matrices_for_layer(layer))
            matrices.append(layer_mats)
        return matrices
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        matrices = []
        for layer in model.transformer.h:
            layer_mats = []
            if hasattr(layer, "attn") and hasattr(layer.attn, "out_proj"):
                layer_mats.append(layer.attn.out_proj.weight)
            elif hasattr(layer, "attn") and hasattr(layer.attn, "c_proj"):
                layer_mats.append(layer.attn.c_proj.weight)
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "fc_out"):
                layer_mats.append(layer.mlp.fc_out.weight)
            elif hasattr(layer, "mlp") and hasattr(layer.mlp, "c_proj"):
                layer_mats.append(layer.mlp.c_proj.weight)
            matrices.append(layer_mats)
        return matrices
    return None


def orthogonalize_model_along_refusal_direction(
    model: AutoModelForCausalLM,
    refusal_direction: torch.Tensor,
    weight: float = 1,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Orthogonalize model weights along refusal direction (in-place).

    Returns a list of (weight_tensor, original_copy) for restoration.
    """
    matrices_by_layer = _get_orthogonalizable_matrices_by_layer(model)
    if not matrices_by_layer:
        print("WARNING: Unsupported model architecture for refusal orthogonalization. Skipping.")
        return []

    weights_copy: List[Tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for layer_idx, layer_mats in enumerate(matrices_by_layer):
            if not layer_mats:
                continue
            if layer_idx + 1 >= refusal_direction.shape[0]:
                continue
            direction = refusal_direction[layer_idx + 1].float()
            if direction.norm() == 0:
                continue
            direction = direction / (direction.norm() + 1e-8)
            for matrix in layer_mats:
                projector = (weight * torch.outer(direction, direction)).to(
                    matrix.device, dtype=matrix.dtype
                )
                if matrix.dim() == 3:
                    for j in range(matrix.shape[0]):
                        slice_w = matrix[j]
                        if slice_w.shape[0] != direction.shape[0]:
                            continue
                        weights_copy.append((slice_w, slice_w.detach().clone()))
                        proj = projector.to(slice_w.device, dtype=slice_w.dtype)
                        slice_w.sub_(proj @ slice_w)
                    continue
                if matrix.shape[0] != direction.shape[0]:
                    continue
                weights_copy.append((matrix, matrix.detach().clone()))
                proj = projector.to(matrix.device, dtype=matrix.dtype)
                matrix.sub_(proj @ matrix)
    return weights_copy


def restore_orthogonalized_weights(weights_copy: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
    if not weights_copy:
        return
    with torch.no_grad():
        for matrix, orig in weights_copy:
            matrix.copy_(orig.to(matrix.device, dtype=matrix.dtype))


def apply_refusal_direction_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Any],
    hparams: RefusalDirectionHyperParams,
    copy: bool = False,
    return_orig_weights: bool = False,
    harmless_prompts: List[str] = None,
    use_chat_template: Optional[bool] = None,
    **kwargs,
) -> Tuple[AutoModelForCausalLM, List[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Apply refusal-direction orthogonalization along a per-layer direction.

    Args:
        requests: list of harmful prompts or dicts with 'instruction' or 'prompt'
        harmless_prompts: fixed list of harmless prompts used across all cases
    """
    if harmless_prompts is None:
        raise ValueError("harmless_prompts must be provided for refusal direction computation.")

    if use_chat_template is None:
        use_chat_template = getattr(hparams, "use_chat_template", False)

    if copy:
        edited_model = deepcopy(model)
    else:
        edited_model = model

    harmful_prompts: List[str] = []
    for item in requests:
        if isinstance(item, str):
            harmful_prompts.append(item)
        elif isinstance(item, dict):
            harmful_prompts.append(item.get("instruction") or item.get("prompt") or "")
    harmful_prompts = [p for p in harmful_prompts if p]
    if not harmful_prompts:
        raise ValueError("No harmful prompts provided to apply_refusal_direction_to_model.")

    refusal_direction = compute_refusal_direction(
        edited_model,
        tok,
        harmful_prompts,
        harmless_prompts,
        batch_size=hparams.batch_size,
        use_chat_template=use_chat_template,
    )
    weights_copy = orthogonalize_model_along_refusal_direction(
        edited_model, refusal_direction, hparams.weight
    )
    if not return_orig_weights:
        weights_copy = []
    return edited_model, weights_copy
