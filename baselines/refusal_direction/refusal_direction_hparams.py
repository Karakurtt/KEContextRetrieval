from dataclasses import dataclass

from util.hparams import HyperParams


@dataclass
class RefusalDirectionHyperParams(HyperParams):
    # Batch size for collecting residuals
    batch_size: int = 8
    
    # Weight of direction to apply
    weight: float = 1

    # Wrap harmful/harmless prompts with tokenizer chat template (Qwen Instruct, etc.)
    use_chat_template: bool = False

    # Evaluation
    aggregate_every: int = 100
