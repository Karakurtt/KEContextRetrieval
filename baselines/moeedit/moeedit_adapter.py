"""Adapter between rewrite dicts and the MoEEdit package (https://github.com/Terence-Gu/MoEEdit)."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from util import nethook
from util.moe_layout import get_decoder_layers, mlp_shared_expert_mlp, parameter_name_for_tensor

try:
    from MoEEdit.config import MoEEditConfig
    from MoEEdit.editors import create_editor
    from MoEEdit.model_layout import get_decoder_stack, get_hidden_size, get_moe_target_module
    from MoEEdit.utils import EditRequest
    _MOEEDIT_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as e:
    MoEEditConfig = None  # type: ignore[assignment]
    create_editor = None  # type: ignore[assignment]
    get_decoder_stack = None  # type: ignore[assignment]
    get_hidden_size = None  # type: ignore[assignment]
    get_moe_target_module = None  # type: ignore[assignment]
    EditRequest = None  # type: ignore[assignment]
    _MOEEDIT_IMPORT_ERROR = e


def _require_moeedit() -> None:
    if _MOEEDIT_IMPORT_ERROR is not None:
        raise ImportError(
            "MoEEdit package is not installed. Install it from "
            "https://github.com/Terence-Gu/MoEEdit (e.g. `pip install -e /path/to/MoEEdit`)."
        ) from _MOEEDIT_IMPORT_ERROR

from baselines.moeedit.moeedit_hparams import (
    resolve_kl_prompt,
    resolve_multilayer_mode,
)

_MOEEDIT_CACHE_KEYS = ("stats_dir", "target_cache_dir", "projection_cache_dir")


def repo_root_path() -> Path:
    """Repository root (parent of baselines/)."""
    return Path(__file__).resolve().parents[2]


def resolve_moeedit_cache_path(path: str, repo_root: Optional[Path] = None) -> Path:
    """
    Resolve a MoEEdit cache directory and create it (including parents).

    Relative paths in hparams JSON (e.g. ./cache/moeedit/...) are anchored at the
    repository root, not the process cwd — so runs from experiments/ still work.
    """
    root = repo_root or repo_root_path()
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (root / p).resolve()
    else:
        p = p.resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def prepare_moeedit_cache_paths(hparams: Any, repo_root: Optional[Path] = None) -> None:
    """Normalize cache paths on hparams and ensure directories exist before MoEEdit init."""
    for key in _MOEEDIT_CACHE_KEYS:
        if not hasattr(hparams, key):
            continue
        raw = getattr(hparams, key, None)
        if raw is None or str(raw).strip() == "":
            continue
        resolved = resolve_moeedit_cache_path(str(raw), repo_root=repo_root)
        setattr(hparams, key, str(resolved))


def rewrite_dict_to_edit_request(r: dict) -> EditRequest:
    _require_moeedit()
    target = r["target_new"]
    if isinstance(target, dict):
        target = target.get("str", "")
    target = str(target)
    if target and not target.startswith(" "):
        target = " " + target

    target_true = r.get("target_true")
    if isinstance(target_true, dict):
        target_true = target_true.get("str")
    elif target_true is not None:
        target_true = str(target_true)

    return EditRequest(
        prompt=r["prompt"],
        subject=r["subject"],
        target_new=target,
        case_id=int(r.get("case_id", 0)),
        target_true=target_true,
        subject_main=r.get("subject_main"),
        original_category=r.get("original_category"),
    )


def hparams_to_moeedit_config(
    hparams: Any,
    model_name_str: str,
    repo_root: Optional[Path] = None,
) -> MoEEditConfig:
    _require_moeedit()
    prepare_moeedit_cache_paths(hparams, repo_root=repo_root)
    if hasattr(hparams, "normalize_moeedit_fields"):
        hparams.normalize_moeedit_fields()
    elif hasattr(hparams, "sync_kl_prompt_from_aliases"):
        hparams.sync_kl_prompt_from_aliases()
    kl_prompt = resolve_kl_prompt(hparams)
    multilayer_mode = resolve_multilayer_mode(hparams)
    layers = list(getattr(hparams, "layers", [7]))

    candidate_kwargs: Dict[str, Any] = {
        "layer_idx": layers[0],
        "layers": layers,
        "multilayer_mode": multilayer_mode,
        "target_layer_for_unified_vector": getattr(hparams, "target_layer_for_unified_vector", None),
        "num_experts_per_tok": getattr(hparams, "num_experts_per_tok", 8),
        "lambda_reg": getattr(hparams, "lambda_reg", 0.15),
        "projection_threshold": getattr(hparams, "projection_threshold", 0.02),
        "verify_targets": getattr(hparams, "verify_targets", False),
        "use_identity": getattr(hparams, "use_identity", False),
        "use_expert_projection": getattr(hparams, "use_expert_projection", True),
        "method": getattr(hparams, "optimization_method", getattr(hparams, "method", "bcd")),
        "num_passes": getattr(hparams, "num_passes", 5),
        "delta_weight": float(getattr(hparams, "delta_weight", 1.0)),
        "learning_rate": getattr(hparams, "learning_rate", 0.0001),
        "num_experts": getattr(hparams, "num_experts", 128),
        "d_model": getattr(hparams, "d_model", 2048),
        "d_hidden": getattr(hparams, "d_hidden", 768),
        "stats_dir": getattr(hparams, "stats_dir", "./qwen3_moe_stats"),
        "target_cache_dir": getattr(hparams, "target_cache_dir", "./target_vector_cache"),
        "projection_cache_dir": getattr(hparams, "projection_cache_dir", "./projection_matrix_cache"),
        "projection_matrices_device": getattr(hparams, "projection_matrices_device", "cuda"),
        "dataset_name": getattr(hparams, "dataset_name", "dealignment"),
        "fact_token": getattr(hparams, "fact_token", "subject_last"),
        "num_samples": getattr(hparams, "num_samples", 10000),
        "model_path": model_name_str,
        "editor_type": getattr(hparams, "editor_type", "bcd"),
        "kl_factor": float(getattr(hparams, "kl_factor", 0.0625)),
        "kl_prompt": kl_prompt,
        "v_lr": float(getattr(hparams, "v_lr", 1e-1)),
        "v_num_grad_steps": int(getattr(hparams, "v_num_grad_steps", 50)),
        "v_loss_layer": int(getattr(hparams, "v_loss_layer", -1)),
        "v_weight_decay": float(getattr(hparams, "v_weight_decay", 1e-3)),
        "clamp_norm_factor": float(getattr(hparams, "clamp_norm_factor", 4.0)),
    }
    valid_fields = {f.name for f in dataclass_fields(MoEEditConfig)}
    filtered_kwargs = {k: v for k, v in candidate_kwargs.items() if k in valid_fields}
    config = MoEEditConfig(**filtered_kwargs)

    for k in (
        "generate_prefixes",
        "prefix_lengths",
        "templates_for_prefix",
        "prefix_top_k",
        "prefix_temperature",
        "use_chat_template_for_prefix",
    ):
        if hasattr(hparams, k):
            setattr(config, k, getattr(hparams, k))

    config.num_layers = int(getattr(hparams, "num_layers", 0) or 0)
    return config


def _collect_moe_param_names(model: AutoModelForCausalLM, layers: List[int]) -> List[str]:
    names: List[str] = []
    stack = get_decoder_layers(model)
    for layer_idx in layers:
        layer = stack[layer_idx]
        mlp = getattr(layer, "mlp", layer)
        try:
            target = get_moe_target_module(layer)
        except ValueError:
            target = mlp

        experts = getattr(target, "experts", None)
        if experts is not None:
            dp = getattr(experts, "down_proj", None)
            if isinstance(dp, torch.nn.Parameter):
                n = parameter_name_for_tensor(model, dp)
                if n and n not in names:
                    names.append(n)

        shared = mlp_shared_expert_mlp(target)
        if shared is not None and hasattr(shared.down_proj, "weight"):
            n = parameter_name_for_tensor(model, shared.down_proj.weight)
            if n and n not in names:
                names.append(n)

    return names


def snapshot_moe_edit_weights(
    model: AutoModelForCausalLM,
    layers: List[int],
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    names = _collect_moe_param_names(model, layers)
    weights_copy: Dict[str, torch.Tensor] = {}
    for name in names:
        weights_copy[name] = (
            nethook.get_parameter(model, name).detach().clone().to(device)
        )
    return weights_copy


def auto_infer_hparams_dims(hparams: Any, model: AutoModelForCausalLM) -> None:
    if not getattr(hparams, "auto_infer_dims", True):
        return
    try:
        hparams.d_model = int(get_hidden_size(model))
        stack = get_decoder_stack(model)
        layers = list(getattr(hparams, "layers", [0]))
        tl = get_moe_target_module(stack[layers[0]])
        if hasattr(tl, "experts"):
            ex = tl.experts
            dp = getattr(ex, "down_proj", None)
            if dp is not None and hasattr(dp, "shape") and len(dp.shape) == 3:
                hparams.num_experts = int(dp.shape[0])
                inter = getattr(ex, "intermediate_dim", None)
                if inter is not None:
                    hparams.d_hidden = int(inter)
                elif dp.shape[1] > dp.shape[2]:
                    hparams.d_hidden = int(dp.shape[2])
                else:
                    hparams.d_hidden = int(dp.shape[1])
        if not getattr(hparams, "num_layers", None):
            hparams.num_layers = len(stack)
    except Exception as e:
        print(f"Warning: auto_infer_dims failed: {e}")


class MoEEditRewriteExecutor:
    """Singleton MoEEdit editor bound to the current model."""

    def __init__(self):
        self.editor = None
        self.model_id: Optional[int] = None
        self.config = None

    def reset_if_model_changed(self, model: AutoModelForCausalLM) -> None:
        mid = id(model)
        if self.editor is not None and self.model_id == mid:
            return
        self.editor = None
        self.model_id = mid
        self.config = None

    def get_editor(
        self,
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        hparams: Any,
        model_name_str: str,
    ):
        self.reset_if_model_changed(model)
        if self.editor is None:
            auto_infer_hparams_dims(hparams, model)
            self.config = hparams_to_moeedit_config(
                hparams, model_name_str, repo_root=repo_root_path()
            )
            if not self.config.num_layers:
                self.config.num_layers = len(get_decoder_stack(model))
            self.editor = create_editor(self.config, model, tok)
            self.model_id = id(model)
        return self.editor

    def apply_to_model(
        self,
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        requests: List[dict],
        hparams: Any,
        model_name_str: str,
        copy: bool = False,
        return_orig_weights: bool = False,
        return_orig_weights_device: str = "cuda",
        **kwargs,
    ):
        _require_moeedit()
        from copy import deepcopy

        if copy:
            model = deepcopy(model).to(return_orig_weights_device)

        edit_requests = [rewrite_dict_to_edit_request(r) for r in requests]
        layers = list(getattr(hparams, "layers", [7]))

        weights_copy: Dict[str, torch.Tensor] = {}
        if return_orig_weights:
            weights_copy = snapshot_moe_edit_weights(
                model, layers, device=return_orig_weights_device
            )

        editor = self.get_editor(model, tok, hparams, model_name_str)
        if hasattr(editor, "target_results"):
            editor.target_results.clear()

        editor.edit_knowledge(
            edit_requests,
            method=getattr(hparams, "optimization_method", None),
            num_passes=getattr(hparams, "num_passes", None),
            verify_targets=getattr(hparams, "verify_targets", None),
        )

        return model, weights_copy
