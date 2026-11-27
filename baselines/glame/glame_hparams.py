from dataclasses import dataclass
from typing import List, Optional

from util.hparams import HyperParams


@dataclass
class GLAMEHyperParams(HyperParams):
    # Method
    layers: List[int]
    fact_token: str
    gnn_num_grad_steps: int
    gnn_loss_layer: int
    gnn_lr: float
    gnn_weight_decay: float
    clamp_norm_factor: float
    kl_factor: float
    mom2_adjustment: bool
    early_stopping_loss: float
    context_template_length_params: List[List[int]]
    subgraph_size: int
    get_repr_layer: int
    gnn_fact_token_strategy: str
    gnn_dim_factor: float
    gnn_attn_drop: float
    gnn_feat_drop: float
    compute_v_strategy: str
    use_predefined_context: bool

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

    # Prompting
    nll_prompt: str = "{} is a"
    use_context_cache: bool = False
    prompts_for_prefix: Optional[List[str]] = None
    use_chat_template: bool = False
    top_k: int = 5
    temperature: float = 1.0

    # Evaluation
    aggregate_every: int = 500
    use_contrast_graph: bool = False
    use_separate_gnn: bool = False
    # If True, return the delta from the step with lowest total loss
    # (unconditional argmin; when False, keep legacy min_loss+0.1 heuristic).
    v_select_best: bool = True
