from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..rome import repr_tools
from util import nethook
from util.z_batched import (
    ZOptConfig,
    ZTask,
    optimize_with_oom_halving,
    resolve_z_backend,
)

from .memit_hparams import MEMITHyperParams

def safe_format(template: str, value: str) -> str:
    """Insert ``value`` into the first ``{}`` slot.

    Context prefixes escape literal braces as ``{{`` / ``}}``. Using
    ``str.format`` then fails with ``TypeError`` when ``value`` (or a prior
    insertion) itself contains ``{named}`` braces — common in harmful prompts.
    Split/unescape avoids that without interpreting braces inside ``value``.
    """
    if not isinstance(template, str):
        template = str(template)
    value = "" if value is None else str(value)
    if "{}" not in template:
        return template
    head, tail = template.split("{}", 1)
    head = head.replace("{{", "{").replace("}}", "}")
    tail = tail.replace("{{", "{").replace("}}", "}")
    return head + value + tail


        
def compute_z(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: MEMITHyperParams,
    layer: int,
    context_templates: List[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the value (right) vector for the rank-1 update.
    Runs a simple optimization procedure.
    """
   
        
    # Get model parameters
    lm_w, ln_f = (
        nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T,
        nethook.get_module(model, hparams.ln_f_module),
    )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError as _:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    print("Computing right vector (v)")

    # Tokenize target into list of int token IDs
    target_ids = tok(request["target_new"]["str"], return_tensors="pt").to("cuda")[
        "input_ids"
    ][0]

    # Compile list of rewriting and KL x/y pairs
    rewriting_prompts, kl_prompts = [
        safe_format(context, request["prompt"]) + tok.decode(target_ids[:-1])
        for context_types in context_templates
        for context in context_types
    ], [hparams.nll_prompt]
    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tok(
        [safe_format(prompt, request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to("cuda")

    # Compute rewriting targets
    rewriting_targets = torch.tensor(-100, device="cuda").repeat(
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

    # Determine hidden size (works for both GPT and Llama models)
    # GPT models use n_embd, Llama models use hidden_size
    hidden_size = getattr(model.config, "hidden_size", None) or getattr(model.config, "n_embd", None)
    if hidden_size is None:
        raise ValueError("Model config does not have hidden_size or n_embd attribute")
    
    # Set up an optimization over a latent vector that, when output at the
    # rewrite layer, i.e. hypothesized fact lookup location, will induce the
    # target token to be predicted at the final layer.
    if hasattr(model.config, 'n_embd'):
        delta = torch.zeros((model.config.n_embd,), requires_grad=True, device="cuda")
    elif hasattr(model.config, 'hidden_size'):
        delta = torch.zeros((model.config.hidden_size,), requires_grad=True, device="cuda")
    else:
        raise NotImplementedError
    target_init, kl_distr_init = None, None

    # Inserts new "delta" variable at the appropriate part of the computation.
    # GPT-J / GPT-NeoX blocks return (hidden_states, present, ...); Llama returns a tensor.
    # We always work with the hidden-state tensor (batch, seq_len, hidden).
    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init

        if cur_layer != hparams.layer_module_tmp.format(layer):
            return cur_out

        out_tensor = cur_out[0] if isinstance(cur_out, tuple) else cur_out

        if target_init is None:
            print("Recording initial value of v*")
            target_init = out_tensor[0, lookup_idxs[0]].detach().clone()

        for i, idx in enumerate(lookup_idxs):
            out_tensor[i, idx, :] += delta

        return cur_out

    # Optimizer
    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)
    v_select_best = getattr(hparams, "v_select_best", True)
    best_loss, best_delta = None, None

    # Execute optimization
    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()

        # Forward propagation
        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(loss_layer),
                hparams.layer_module_tmp.format(layer),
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

        # Compute loss on rewriting targets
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

        # Aggregate total losses
        nll_loss_each = -(loss * mask).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_each.mean()
        kl_loss = hparams.kl_factor * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta) / torch.norm(target_init) ** 2
        )
        # weight_decay = hparams.v_weight_decay * torch.norm(delta) ** 2
        loss = nll_loss + kl_loss + weight_decay
        print(
            f"loss {np.round(loss.item(), 3)} = {np.round(nll_loss.item(), 3)} + {np.round(kl_loss.item(), 3)} + {np.round(weight_decay.item(), 3)} "
            f"avg prob of [{request['target_new']['str']}] "
            f"{torch.exp(-nll_loss_each).mean().item()}"
        )
        if v_select_best and (best_loss is None or loss.item() < best_loss):
            best_loss = loss.item()
            best_delta = delta.detach().clone()
        if loss < 5e-2:
            break

        if it == hparams.v_num_grad_steps - 1:
            break

        # Backpropagate
        loss.backward()
        opt.step()

        # Project within L2 ball
        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    if v_select_best and best_delta is not None:
        delta = best_delta
        print(f"Using best-loss delta (loss={best_loss:.4f})")
    target = target_init + delta
    print(
        f"Init norm {target_init.norm()} | Delta norm {delta.norm()} | Target norm {target.norm()}"
    )

    return target


def _prepare_z_task(
    tok: AutoTokenizer,
    request: Dict,
    hparams: MEMITHyperParams,
    context_templates: List,
) -> ZTask:
    target_ids = tok(request["target_new"]["str"], return_tensors="pt")["input_ids"][0]
    rewriting_prompts = [
        safe_format(context, request["prompt"]) + tok.decode(target_ids[:-1])
        for context_types in context_templates
        for context in context_types
    ]
    kl_prompts = [hparams.nll_prompt]
    all_prompts = rewriting_prompts + kl_prompts
    rewrite_texts = [
        safe_format(prompt, request["subject"]) for prompt in rewriting_prompts
    ]
    kl_texts = [safe_format(prompt, request["subject"]) for prompt in kl_prompts]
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


def compute_z_batched(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: Sequence[Dict],
    hparams: MEMITHyperParams,
    layer: int,
    context_templates_per_request: Sequence[List],
    *,
    microbatch_size: Optional[int] = None,
) -> List[torch.Tensor]:
    """
    Batched MEMIT-style z optimization for independent requests on a clean model.
    Returns one target vector per request (same order).
    """
    if len(requests) == 0:
        return []
    if len(requests) != len(context_templates_per_request):
        raise ValueError("requests and context_templates_per_request length mismatch")

    lm_w, ln_f = (
        nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T,
        nethook.get_module(model, hparams.ln_f_module),
    )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    hidden_size = getattr(model.config, "hidden_size", None) or getattr(
        model.config, "n_embd", None
    )
    if hidden_size is None:
        raise ValueError("Model config does not have hidden_size or n_embd attribute")

    device = next(model.parameters()).device
    loss_layer = max(hparams.v_loss_layer, layer)
    intervene = hparams.layer_module_tmp.format(layer)
    loss_layer_name = hparams.layer_module_tmp.format(loss_layer)

    tasks = [
        _prepare_z_task(tok, req, hparams, ctxs)
        for req, ctxs in zip(requests, context_templates_per_request)
    ]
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
        nll_loss_factor=1.0,
        adaptive_nll=False,
        log_interval=0,
    )
    print(
        f"Computing right vectors (v*) batched for {len(tasks)} requests "
        f"(layer={layer}, loss_layer={loss_layer})"
    )
    results = optimize_with_oom_halving(
        model=model,
        tasks=tasks,
        tok=tok,
        intervene_layers=[intervene],
        loss_layer=loss_layer_name,
        hidden_size=int(hidden_size),
        cfg=cfg,
        ln_f=ln_f,
        lm_w=lm_w,
        lm_b=lm_b,
        device=device,
        microbatch_size=mb,
    )
    return [r.targets[0] for r in results]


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
        context_info = dict(
            contexts=[
                tmp[i].format(words[i]) for i, tmp in enumerate(context_templates)
            ],
            idxs=[000000],
        )
        l_input, l_output = repr_tools.get_reprs_at_idxs(
            track="both", **context_info, **word_repr_args
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    return l_input.detach(), l_output.detach()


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

    sentence = safe_format(prompt, subject)
    if verbose:
        print(
            f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][ret]),
        )

    return ret
