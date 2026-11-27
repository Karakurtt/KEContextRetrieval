from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.rome import repr_tools
from util import nethook
from util.z_batched import (
    ZOptConfig,
    ZTask,
    optimize_with_oom_halving,
)

from .pmet_hparams import PMETHyperParams


def _uses_hidden_size(config) -> bool:
    """Check if model uses hidden_size (LLaMA, QWEN, GPT-Neo) vs n_embd (GPT-2)."""
    return hasattr(config, "hidden_size") and (
        "neo" in getattr(config, "_name_or_path", "").lower()
        or "llama" in getattr(config, "_name_or_path", "").lower()
        or "qwen" in getattr(config, "_name_or_path", "").lower()
    )


def compute_zs(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: PMETHyperParams,
    layer: int,
    context_templates: List[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the value (right) vector for the rank-1 update.
    Runs a simple optimization procedure.
    """

    # Get model parameters
    model_path = getattr(model.config, "_name_or_path", "")
    if "neo" in model_path or "gpt2" in model_path:
        ln_f = nethook.get_module(model, hparams.ln_f_module)
        lm_head_module = nethook.get_module(model, hparams.lm_head_module)
        lm_w = nethook.get_parameter(lm_head_module, "weight").T
    else:
        lm_w, ln_f = (
            nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T,
            nethook.get_module(model, hparams.ln_f_module),
        )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    print("Computing right vector (v)")

    device = next(model.parameters()).device
    target_ids = tok.encode(
        request["target_new"], return_tensors="pt", add_special_tokens=False
    ).to(device)[0]

    # Compile list of rewriting and KL x/y pairs
    rewriting_prompts, kl_prompts = [
        context.format(request["prompt"]) + tok.decode(target_ids[:-1])
        for context_types in context_templates
        for context in context_types
    ], [hparams.nll_prompt]
    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tok(
        [prompt.format(request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to(device)

    # Compute rewriting targets
    rewriting_targets = torch.tensor(-100, device=device).repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids) : ex_len] = target_ids

    # Compute indices of the tokens where the fact is looked up
    lookup_idxs = [
        find_fact_lookup_idx(
            prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0)
        )
        for i, prompt in enumerate(all_prompts)
    ]

    # Finalize rewrite and loss layers
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    # Set up an optimization over a latent vector
    hidden_dim = (
        model.config.hidden_size
        if _uses_hidden_size(model.config)
        else model.config.n_embd
    )
    delta_attn = torch.zeros((hidden_dim,), requires_grad=True, device=device)
    delta_mlp = torch.zeros((hidden_dim,), requires_grad=True, device=device)
    target_init_attn, target_init_mlp, kl_distr_init = None, None, None

    # Inserts new "delta" variable at the appropriate part of the computation.
    # Layer outputs may be a plain (batch, seq, hidden) tensor or a tuple (HF decoders).
    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init_attn, target_init_mlp

        if cur_layer == hparams.mlp_module_tmp.format(layer):
            out_tensor = cur_out[0] if isinstance(cur_out, tuple) else cur_out
            if target_init_mlp is None:
                print("Recording initial value of v* in mlp")
                target_init_mlp = out_tensor[0, lookup_idxs[0]].detach().clone()

            for i, idx in enumerate(lookup_idxs):
                out_tensor[i, idx, :] += delta_mlp
        if cur_layer == hparams.attn_module_tmp.format(layer):
            out_tensor = cur_out[0] if isinstance(cur_out, tuple) else cur_out
            if target_init_attn is None:
                print("Recording initial value of v* in attn")
                target_init_attn = out_tensor[0, lookup_idxs[0]].detach().clone()

            for i, idx in enumerate(lookup_idxs):
                out_tensor[i, idx, :] += delta_attn
        return cur_out

    # Optimizer
    opt = torch.optim.Adam([delta_mlp, delta_attn], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)
    nll_loss_factor = hparams.nll_loss_factor
    kl_factor = hparams.kl_factor
    v_select_best = getattr(hparams, "v_select_best", True)
    best_loss, best_delta_mlp, best_delta_attn = None, None, None
    # Execute optimization
    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()

        # Forward propagation
        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(loss_layer),
                hparams.mlp_module_tmp.format(layer),
                hparams.attn_module_tmp.format(layer),
            ],
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            logits = model(**input_tok).logits

            # Compute distribution for KL divergence
            kl_logits = torch.stack(
                [
                    logits[i - len(kl_prompts), idx, :]
                    for i, idx in enumerate(lookup_idxs[-len(kl_prompts) :])
                ],
                dim=0,
            )
            kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()

        # Compute loss on rewriting targets (same tuple/tensor handling as MEMIT compute_z)
        layer_out = tr[hparams.layer_module_tmp.format(loss_layer)].output
        full_repr = (layer_out[0] if isinstance(layer_out, tuple) else layer_out)[
            : len(rewriting_prompts)
        ]
        log_probs = torch.log_softmax(ln_f(full_repr) @ lm_w + lm_b, dim=2)
        loss = torch.gather(
            log_probs,
            2,
            torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2),
        ).squeeze(2)
        mask = (rewriting_targets != -100).float()
        max_probs = torch.max(log_probs, dim=2)[0]
        max_prob = torch.exp((max_probs * mask).sum(1) / target_ids.size(0)).mean().item()
        # Aggregate total losses
        nll_loss_each = -(loss * mask).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_factor * nll_loss_each.mean()
        kl_loss = kl_factor * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta_mlp) / torch.norm(target_init_mlp) ** 2
            + torch.norm(delta_attn) / torch.norm(target_init_attn) ** 2
        )
        loss = nll_loss + kl_loss + weight_decay
        prob = torch.exp(-nll_loss_each).mean().item()
        print(
            f"loss {np.round(loss.item(), 3)} = {np.round(nll_loss.item(), 3)} + {np.round(kl_loss.item(), 3)} + {np.round(weight_decay.item(), 3)} "
            f"avg prob of [{request['target_new']}] "
            f"{prob}"
        )
        if v_select_best and (best_loss is None or loss.item() < best_loss):
            best_loss = loss.item()
            best_delta_mlp = delta_mlp.detach().clone()
            best_delta_attn = delta_attn.detach().clone()
        if loss < 5e-2:
            break
        if max_prob == prob:
            nll_loss_factor = 0.1 * hparams.nll_loss_factor
            if kl_loss <= 0.01:
                break
        else:
            nll_loss_factor = hparams.nll_loss_factor

        if it == hparams.v_num_grad_steps - 1:
            break

        # Backpropagate
        loss.backward()
        opt.step()

        # Project within L2 ball
        max_norm = hparams.clamp_norm_factor * target_init_mlp.norm()
        if delta_mlp.norm() > max_norm:
            with torch.no_grad():
                delta_mlp[...] = delta_mlp * max_norm / delta_mlp.norm()

        max_norm = hparams.clamp_norm_factor * target_init_attn.norm()
        if delta_attn.norm() > max_norm:
            with torch.no_grad():
                delta_attn[...] = delta_attn * max_norm / delta_attn.norm()

    if v_select_best and best_delta_mlp is not None:
        delta_mlp = best_delta_mlp
        delta_attn = best_delta_attn
        print(f"Using best-loss deltas (loss={best_loss:.4f})")
    target_attn = target_init_attn + delta_attn
    target_mlp = target_init_mlp + delta_mlp
    print(
        f"[ATTN]: Init norm {target_init_attn.norm()} | Delta norm {delta_attn.norm()} | Target norm {target_attn.norm()}",
        f"[MLP]: Init norm {target_init_mlp.norm()} | Delta norm {delta_mlp.norm()} | Target norm {target_mlp.norm()}",
    )

    return target_attn, target_mlp


def _prepare_zs_task(
    tok: AutoTokenizer,
    request: Dict,
    hparams: PMETHyperParams,
    context_templates: List,
) -> ZTask:
    target_new = request["target_new"]
    if isinstance(target_new, dict):
        target_new = target_new.get("str", "")
    target_ids = tok.encode(
        target_new, return_tensors="pt", add_special_tokens=False
    )[0]
    rewriting_prompts = [
        context.format(request["prompt"]) + tok.decode(target_ids[:-1])
        for context_types in context_templates
        for context in context_types
    ]
    kl_prompts = [hparams.nll_prompt]
    all_prompts = rewriting_prompts + kl_prompts
    rewrite_texts = [prompt.format(request["subject"]) for prompt in rewriting_prompts]
    kl_texts = [prompt.format(request["subject"]) for prompt in kl_prompts]
    lookup_idxs = [
        find_fact_lookup_idx(
            prompt, request["subject"], tok, hparams.fact_token, verbose=False
        )
        for prompt in all_prompts
    ]
    return ZTask(
        key=request.get("case_id", id(request)),
        rewrite_texts=rewrite_texts,
        kl_texts=kl_texts,
        lookup_idxs_unpadded=lookup_idxs,
        target_ids=target_ids.cpu(),
    )


def compute_zs_batched(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: Sequence[Dict],
    hparams: PMETHyperParams,
    layer: int,
    context_templates: List,
    *,
    microbatch_size: Optional[int] = None,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Batched PMET z optimization. Returns list of (target_attn, target_mlp).
    """
    if len(requests) == 0:
        return []

    model_path = getattr(model.config, "_name_or_path", "")
    if "neo" in model_path or "gpt2" in model_path:
        ln_f = nethook.get_module(model, hparams.ln_f_module)
        lm_head_module = nethook.get_module(model, hparams.lm_head_module)
        lm_w = nethook.get_parameter(lm_head_module, "weight").T
    else:
        lm_w, ln_f = (
            nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T,
            nethook.get_module(model, hparams.ln_f_module),
        )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    device = next(model.parameters()).device
    hidden_dim = (
        model.config.hidden_size
        if _uses_hidden_size(model.config)
        else model.config.n_embd
    )
    loss_layer = max(hparams.v_loss_layer, layer)
    # Module order: index 0 = mlp, index 1 = attn (matches serial delta naming)
    intervene_layers = [
        hparams.mlp_module_tmp.format(layer),
        hparams.attn_module_tmp.format(layer),
    ]
    loss_layer_name = hparams.layer_module_tmp.format(loss_layer)

    tasks = [_prepare_zs_task(tok, req, hparams, context_templates) for req in requests]
    mb = microbatch_size
    if mb is None:
        mb = getattr(hparams, "z_batch_size", None)

    cfg = ZOptConfig(
        v_lr=hparams.v_lr,
        v_num_grad_steps=hparams.v_num_grad_steps,
        v_weight_decay=hparams.v_weight_decay,
        kl_factor=hparams.kl_factor,
        clamp_norm_factor=hparams.clamp_norm_factor,
        v_select_best=getattr(hparams, "v_select_best", True),
        early_stop_loss=5e-2,
        nll_loss_factor=float(hparams.nll_loss_factor),
        adaptive_nll=True,
        log_interval=0,
    )
    print(
        f"Computing PMET right vectors (v*) batched for {len(tasks)} requests "
        f"(layer={layer}, loss_layer={loss_layer})"
    )
    results = optimize_with_oom_halving(
        model=model,
        tasks=tasks,
        tok=tok,
        intervene_layers=intervene_layers,
        loss_layer=loss_layer_name,
        hidden_size=int(hidden_dim),
        cfg=cfg,
        ln_f=ln_f,
        lm_w=lm_w,
        lm_b=lm_b,
        device=device,
        microbatch_size=mb,
    )
    # targets[0]=mlp, targets[1]=attn
    return [(r.targets[1], r.targets[0]) for r in results]


def get_module_input_output_at_words(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_templates: List[str],
    words: List[str],
    module_template: str,
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    """
    Retrieves detached representations for a word at the input and
    output of a particular layer module.
    """

    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_template,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        context_info = dict(
            context_templates=context_templates,
            words=words,
        )
        subtoken = fact_token_strategy[len("subject_") :]
        l_input, l_output = repr_tools.get_reprs_at_word_tokens(
            track="both", subtoken=subtoken, **context_info, **word_repr_args
        )
    elif fact_token_strategy == "last":
        raise Exception("This is definitely bugged, fix it.")
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    return l_input.detach(), l_output.detach()


def get_modules_input_output_at_words(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_templates: List[str],
    words: List[str],
    module_templates: List[str],
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    """
    Retrieves detached representations for a word at the input and
    output of a particular layer module (for multiple modules).
    """

    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_templates,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        context_info = dict(
            context_templates=context_templates,
            words=words,
        )
        subtoken = fact_token_strategy[len("subject_") :]
        l_input1, l_input2 = repr_tools.get_inputs_at_word_tokens(
            track="in", subtoken=subtoken, **context_info, **word_repr_args
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    return l_input1.detach(), l_input2.detach()


def find_fact_lookup_idx(
    prompt: str,
    subject: str,
    tok: AutoTokenizer,
    fact_token_strategy: str,
    verbose=True,
) -> int:
    """
    Computes hypothesized fact lookup index given a sentence and subject.
    """

    ret = None
    if fact_token_strategy == "last":
        ret = -1
    elif (
        "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0
    ):
        ret = repr_tools.get_words_idxs_in_templates(
            tok=tok,
            context_templates=[prompt],
            words=[subject],
            subtoken=fact_token_strategy[len("subject_") :],
        )[0][0]
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    sentence = prompt.format(subject)
    if verbose:
        print(
            f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][ret]),
        )

    return ret
