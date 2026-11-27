from dataclasses import dataclass
from typing import List, Optional

from util.hparams import HyperParams


@dataclass
class ROMEHyperParams(HyperParams):
    # Method
    layers: List[int]
    fact_token: str
    v_num_grad_steps: int
    v_lr: float
    v_loss_layer: int
    v_weight_decay: float
    clamp_norm_factor: float
    kl_factor: float
    mom2_adjustment: bool
    context_template_length_params: List[List[int]]
    prompts_for_prefix: Optional[List[str]]
    use_chat_template: bool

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
    aggregate_every: int = 500

    # Generation parameters
    top_k: int = 5
    temperature: float = 1.0
    nll_prompt: str = "{} is a"
    # If True, return the delta from the optimization step with lowest total loss
    # (nll + kl + weight_decay) instead of the final-step delta.
    v_select_best: bool = True