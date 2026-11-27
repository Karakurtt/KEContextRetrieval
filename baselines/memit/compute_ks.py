from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .compute_z import get_module_input_output_at_words, safe_format
from .memit_hparams import MEMITHyperParams


def compute_ks(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: Dict,
    hparams: MEMITHyperParams,
    layer: int,
    context_templates_per_request: List[List[str]],
):
    contexts = []
    words = []
    context_type_lens = []
    for request, context_templates in zip(requests, context_templates_per_request):
        lengths = [len(context_type) for context_type in context_templates]
        context_type_lens.append(lengths)
        for context_type in context_templates:
            for context in context_type:
                contexts.append(safe_format(context, request["prompt"]))
                words.append(request["subject"])

    layer_ks = get_module_input_output_at_words(
        model,
        tok,
        layer,
        context_templates=contexts,
        words=words,
        module_template=hparams.rewrite_module_tmp,
        fact_token_strategy=hparams.fact_token,
    )[0]

    ans = []
    offset = 0
    for lengths in context_type_lens:
        context_len = sum(lengths)
        csum = np.cumsum([0] + lengths).tolist()
        tmp = []
        for j in range(len(csum) - 1):
            start, end = csum[j], csum[j + 1]
            tmp.append(layer_ks[offset + start : offset + end].mean(0))
        ans.append(torch.stack(tmp, 0).mean(0))
        offset += context_len

    return torch.stack(ans, dim=0)
