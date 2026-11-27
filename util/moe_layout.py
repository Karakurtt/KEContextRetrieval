"""Minimal MoE layout helpers (no MoEEdit dependency)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch.nn as nn


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    inner = getattr(model, "model", None)
    if inner is None:
        raise ValueError("Unsupported model: expected attribute `model` on the root module.")
    lm = getattr(inner, "language_model", None)
    if lm is not None and hasattr(lm, "layers"):
        return lm.layers
    layers = getattr(inner, "layers", None)
    if layers is not None:
        return layers
    raise ValueError("Could not resolve decoder layers.")


def is_moe_decoder_layer(layer: nn.Module) -> bool:
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return False
    if getattr(mlp, "experts", None) is not None and (
        hasattr(mlp, "gate") or hasattr(mlp, "router")
    ):
        return True
    return hasattr(layer, "experts") and hasattr(layer, "router")


def is_moe_model(model: nn.Module) -> bool:
    try:
        stack = get_decoder_layers(model)
    except ValueError:
        return False
    return any(is_moe_decoder_layer(layer) for layer in stack)


def mlp_shared_expert_mlp(mlp: nn.Module) -> Optional[nn.Module]:
    se = getattr(mlp, "shared_expert", None)
    if se is None:
        return None
    dp = getattr(se, "down_proj", None)
    if dp is None:
        return None
    w = getattr(dp, "weight", None)
    if w is None or not hasattr(w, "shape"):
        return None
    return se


def moe_ffn_matrices_for_layer(layer: nn.Module) -> List[nn.Parameter]:
    """Return 2D weight tensors in the MoE FFN path suitable for refusal orthogonalization."""
    mats: List[nn.Parameter] = []
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return mats

    if hasattr(mlp, "down_proj") and hasattr(mlp.down_proj, "weight"):
        mats.append(mlp.down_proj.weight)

    shared = mlp_shared_expert_mlp(mlp)
    if shared is not None and hasattr(shared.down_proj, "weight"):
        mats.append(shared.down_proj.weight)

    experts = getattr(mlp, "experts", None)
    if experts is None:
        return mats

    dp = getattr(experts, "down_proj", None)
    if isinstance(dp, nn.Parameter) and dp.dim() == 3:
        for j in range(dp.shape[0]):
            mats.append(dp[j])
        return mats

    if hasattr(experts, "__len__"):
        for exp in experts:
            if hasattr(exp, "down_proj") and hasattr(exp.down_proj, "weight"):
                mats.append(exp.down_proj.weight)

    return mats


def parameter_name_for_tensor(model: nn.Module, tensor: nn.Parameter) -> Optional[str]:
    for name, param in model.named_parameters():
        if param is tensor:
            return name
    return None


def snapshot_parameter_dict(model: nn.Module, names: List[str]) -> dict:
    from util import nethook

    out = {}
    for name in names:
        out[name] = nethook.get_parameter(model, name).detach().clone()
    return out
