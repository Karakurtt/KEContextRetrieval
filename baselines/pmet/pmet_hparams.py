from dataclasses import dataclass, field
from typing import List, Optional

from util.hparams import HyperParams


@dataclass
class PMETHyperParams(HyperParams):
    # Method
    layers: List[int]
    layer_selection: str  # "all" or "random"
    fact_token: str
    v_num_grad_steps: int
    v_lr: float
    v_loss_layer: int
    v_weight_decay: float
    clamp_norm_factor: float
    kl_factor: float
    mom2_adjustment: bool
    mom2_update_weight: float
    nll_loss_factor: float
    # Module templates
    rewrite_module_tmp: str
    rewrite_module_tmps: List[str]
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    # Statistics
    mom2_dataset: str
    mom2_n_samples: int
    mom2_dtype: str

    # Optional - loaded from globals or JSON
    nll_prompt: str = "{} is a"
    use_context_cache: bool = False
    alg_name: str = "PMET"
    device: int = 0
    model_name: str = ""
    stats_dir: Optional[str] = None
    # Context generation (Qwen/LLaMA: match MEMIT / evaluate_new hparams)
    context_template_length_params: List[List[int]] = field(
        default_factory=lambda: [[10, 5]]
    )
    prompts_for_prefix: Optional[List[str]] = None
    use_chat_template: bool = False
    top_k: int = 5
    temperature: float = 1.0
    aggregate_every: int = 500

    max_length: int = 40
    batch_size: int = 1
    model_parallel: bool = False
    # If True, return the delta from the step with lowest total loss.
    v_select_best: bool = True
    # Target-vector (z) optimization backend: "auto" / "batched" / "serial".
    z_backend: str = "auto"
    z_batch_size: Optional[int] = None
