"""Apply MoEEdit to a model within the KEContextRetrieval evaluation pipeline."""

from __future__ import annotations

from typing import Dict, List, Tuple

from transformers import AutoModelForCausalLM, AutoTokenizer

from .moeedit_adapter import MoEEditRewriteExecutor
from .moeedit_hparams import MoEEditHyperParams

_executor = MoEEditRewriteExecutor()


def apply_moeedit_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: MoEEditHyperParams,
    copy: bool = False,
    return_orig_weights: bool = False,
    return_orig_weights_device: str = "cuda",
    **kwargs,
) -> Tuple[AutoModelForCausalLM, Dict]:
    model_name_str = getattr(model.config, "_name_or_path", "unknown")
    return _executor.apply_to_model(
        model,
        tok,
        requests,
        hparams,
        model_name_str=model_name_str,
        copy=copy,
        return_orig_weights=return_orig_weights,
        return_orig_weights_device=return_orig_weights_device,
        **kwargs,
    )
