from dataclasses import dataclass

from baselines.rome.rome_hparams import ROMEHyperParams


@dataclass
class BIRDHyperParams(ROMEHyperParams):
    # BIRD-specific (paper Table 6: GPT-J alpha=0.001, beta=1.5)
    bird_alpha: float = 0.001
    bird_beta: float = 1.0
