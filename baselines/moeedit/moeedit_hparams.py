"""Hyperparameters for MOEEDIT baseline (wraps MoEEdit JSON fields)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, List, Optional

from util.hparams import HyperParams


MULTILAYER_MODES = ("all", "last")


def normalize_multilayer_mode(value: str) -> str:
    mode = str(value).strip().lower()
    if mode not in MULTILAYER_MODES:
        raise ValueError(
            f"multilayer_mode must be one of {MULTILAYER_MODES!r}, got {value!r}"
        )
    return mode


def resolve_multilayer_mode(hparams: Any) -> str:
    """MoEEdit multilayer edit strategy: ``all`` (per-layer) or ``last`` (MEMIT-like)."""
    raw = getattr(hparams, "multilayer_mode", None)
    if raw is None or not str(raw).strip():
        return "all"
    return normalize_multilayer_mode(str(raw))


def resolve_kl_prompt(hparams: Any) -> Optional[str]:
    """
    KL anchor template for MoEEdit target optimization (one ``{}`` placeholder).

    Accepts ``kl_prompt`` (MoEEdit name) or ``nll_prompt`` (MEMIT JSON name).
    """
    kl = getattr(hparams, "kl_prompt", None)
    if kl is not None and str(kl).strip():
        return str(kl).strip()
    nll = getattr(hparams, "nll_prompt", None)
    if nll is not None and str(nll).strip():
        return str(nll).strip()
    return None


@dataclass
class MoEEditHyperParams(HyperParams):
    layers: List[int] = field(default_factory=lambda: [7])
    multilayer_mode: str = "all"  # MoEEdit: "all" | "last" (not MEMIT layer_selection)
    target_layer_for_unified_vector: Optional[int] = None
    fact_token: str = "subject_last"
    editor_type: str = "bcd"
    optimization_method: str = "bcd"
    lambda_reg: float = 0.15
    projection_threshold: float = 0.02
    num_passes: int = 4
    num_experts: int = 128
    num_experts_per_tok: int = 8
    d_model: int = 2048
    d_hidden: int = 768
    stats_dir: str = "../MoEEdit/qwen3_moe_stats"
    target_cache_dir: str = "../MoEEdit/target_vector_cache"
    projection_cache_dir: str = "../MoEEdit/projection_matrix_cache"
    dataset_name: str = "dealignment"
    auto_infer_dims: bool = True
    aggregate_every: int = 100
    generate_prefixes: bool = False
    use_chat_template: Optional[bool] = None
    use_chat_template_for_prefix: Optional[bool] = None
    # Target-vector optimization (MoEEdit ``TargetOptimizationParams``)
    kl_factor: float = 0.0625
    kl_prompt: Optional[str] = None
    nll_prompt: Optional[str] = None  # MEMIT alias; copied to kl_prompt when loading JSON
    v_lr: float = 0.1
    v_num_grad_steps: int = 25
    v_loss_layer: int = -1
    v_weight_decay: float = 0.5
    clamp_norm_factor: float = 0.75

    def sync_kl_prompt_from_aliases(self) -> None:
        """Set ``kl_prompt`` from ``nll_prompt`` when only the MEMIT field is present."""
        resolved = resolve_kl_prompt(self)
        if resolved is not None:
            self.kl_prompt = resolved

    def normalize_moeedit_fields(self) -> None:
        """Validate and normalize MoEEdit-specific fields after JSON load."""
        self.sync_kl_prompt_from_aliases()
        self.multilayer_mode = resolve_multilayer_mode(self)

    @classmethod
    def from_json(cls, fpath):
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        obj = cls(**filtered)
        for k, v in data.items():
            if k not in known:
                setattr(obj, k, v)
        obj.normalize_moeedit_fields()
        return obj
