import json
from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional

from util.hparams import HyperParams

MULTILAYER_MODES = ("all", "last")
# Target construction. "last": classic MEMIT (z optimised at the deepest edited layer,
# residual spread over layers). "firstforward": FE / forward replay (Liu et al., 2026):
# z optimised at the first edited layer, replayed forward to get a target per layer.
Z_METHODS = ("last", "firstforward")


def normalize_multilayer_mode(value: str) -> str:
    mode = str(value).strip().lower()
    if mode not in MULTILAYER_MODES:
        raise ValueError(
            f"multilayer_mode must be one of {MULTILAYER_MODES!r}, got {value!r}"
        )
    return mode


def resolve_multilayer_mode(hparams: Any) -> str:
    """``all``: per-layer solve (classic MEMIT). ``last``: solve on deepest layer only."""
    raw = getattr(hparams, "multilayer_mode", None)
    if raw is None or not str(raw).strip():
        return "all"
    return normalize_multilayer_mode(str(raw))


def normalize_z_method(value: str) -> str:
    method = str(value).strip().lower()
    if method not in Z_METHODS:
        raise ValueError(f"z_method must be one of {Z_METHODS!r}, got {value!r}")
    return method


def resolve_z_method(hparams: Any) -> str:
    """``last``: classic MEMIT target. ``firstforward``: FE forward-replay targets."""
    raw = getattr(hparams, "z_method", None)
    if raw is None or not str(raw).strip():
        return "last"
    return normalize_z_method(str(raw))


@dataclass
class MEMITHyperParams(HyperParams):
    # Method
    layers: List[int]
    layer_selection: Literal["all", "random"]
    fact_token: Literal[
        "last",
        "subject_first",
        "subject_second",
        "subject_last",
        "subject_first_after_last",
    ]
    v_num_grad_steps: int
    v_lr: float
    v_loss_layer: int
    v_weight_decay: float
    clamp_norm_factor: float
    kl_factor: float
    mom2_adjustment: bool
    mom2_update_weight: float
# Module templates
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    # Statistics
    mom2_dataset: str
    mom2_n_samples: int
    mom2_dtype: str

    # Context / prompting
    context_template_length_params: List[List[int]] = field(
        default_factory=lambda: [[10, 5]]
    )
    prompts_for_prefix: Optional[List[str]] = None
    use_chat_template: bool = False

    # Evaluation
    aggregate_every: int = 100

    # Multilayer edit strategy: "all" (classic MEMIT) or "last" (solve on deepest layer)
    multilayer_mode: str = "all"
    # Global scale on weight deltas (applied after per-layer schedule in multilayer_mode=last)
    delta_weight: float = 1.0

    # Generation parameters
    top_k: int = 5
    temperature: float = 1.0
    nll_prompt: str = "{} is a"
    # If True, return the delta from the step with lowest total loss.
    v_select_best: bool = True
    # Target-vector (z) optimization backend: "auto" / "batched" / "serial".
    z_backend: str = "auto"
    # Microbatch size for batched z; None packs all missing requests.
    z_batch_size: Optional[int] = None
    # Target construction: "last" (classic MEMIT) or "firstforward" (FE forward replay).
    z_method: str = "last"

    # Ablation: permute the per-request context templates inside the edit batch, so
    # every request is edited under contexts generated for a different subject.
    shuffle_context_templates: bool = False
    shuffle_context_seed: int = 42

    def normalize_multilayer_fields(self) -> None:
        self.multilayer_mode = resolve_multilayer_mode(self)
        self.z_method = resolve_z_method(self)

    @classmethod
    def from_json(cls, fpath):
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        obj = cls(**data)
        obj.normalize_multilayer_fields()
        return obj