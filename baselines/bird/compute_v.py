from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.rome import repr_tools
from util import nethook

from .bird_hparams import BIRDHyperParams


def _safe_format(template: str, value: str) -> str:
    try:
        return template.format(value)
    except (IndexError, KeyError, ValueError):
        if "{}" in template:
            return template.replace("{}", value, 1)
        return template


def _get_hidden_size(model) -> int:
    if hasattr(model.config, "hidden_size"):
        return model.config.hidden_size
    if hasattr(model.config, "n_embd"):
        return model.config.n_embd
    raise AttributeError("Model config has neither hidden_size nor n_embd")


def get_mean_repr(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    text: str,
    context_templates: List[str],
    layer: int,
    module_template: str,
    subtoken: str = "last",
) -> torch.Tensor:
    """
    Computes R(text | x_j + text) for each context x_j and returns the mean.
    Uses the output of the specified layer (rewrite layer).
    """
    if not text or not context_templates:
        h = _get_hidden_size(model)
        return torch.zeros(h, device=next(model.parameters()).device)
    templates_with_placeholder = [t if "{}" in t else t + " {}" for t in context_templates]
    contexts = [_safe_format(t, text) for t in templates_with_placeholder]
    words = [text] * len(contexts)
    try:
        idxs = repr_tools.get_words_idxs_in_templates(
            tok=tok,
            context_templates=templates_with_placeholder,
            words=words,
            subtoken=subtoken,
        )
    except (ValueError, IndexError):
        idxs = [[-1] for _ in contexts]
    out_reprs = repr_tools.get_reprs_at_idxs(
        model=model,
        tok=tok,
        contexts=contexts,
        idxs=idxs,
        layer=layer,
        module_template=module_template,
        track="out",
    )
    return out_reprs.mean(0)


def compute_v(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: BIRDHyperParams,
    layer: int,
    left_vector: torch.Tensor,
    context_templates: List[str],
) -> torch.Tensor:
    """
    Computes the value (right) vector for the rank-1 update.
    Runs optimization with ROME loss plus BIRD representation-matching losses (L1-L4).
    L2 and L4 are skipped when relation_inv is not available.
    """

    print("Computing right vector (v) [BIRD]")

    relation_str = request.get("relation_str")
    if relation_str is None:
        relation_str = request["prompt"].replace("{}", "").strip()
    r_inv = request.get("relation_inv")

    target_ids = tok(request["target_new"]["str"], return_tensors="pt").to("cuda")[
        "input_ids"
    ][0]

    rewriting_prompts, kl_prompts = [
        _safe_format(context, request["prompt"]) + tok.decode(target_ids[:-1])
        for context in context_templates
    ], [hparams.nll_prompt]
    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tok(
        [_safe_format(prompt, request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to("cuda")

    rewriting_targets = torch.tensor(-100, device="cuda").repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids) : ex_len] = target_ids

    lookup_idxs = [
        find_fact_lookup_idx(
            prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0)
        )
        for i, prompt in enumerate(all_prompts)
    ]

    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    h_size = _get_hidden_size(model)
    delta = torch.zeros((h_size,), requires_grad=True, device="cuda")
    target_init, kl_distr_init = None, None

    subtoken = (
        hparams.fact_token[len("subject_") :]
        if "subject_" in hparams.fact_token
        else "last"
    )

    with torch.no_grad():
        repr_r = get_mean_repr(
            model, tok, relation_str, context_templates, layer, hparams.mlp_module_tmp, subtoken
        ).to("cuda")
        repr_o_star = get_mean_repr(
            model,
            tok,
            request["target_new"]["str"].strip(),
            context_templates,
            layer,
            hparams.mlp_module_tmp,
            subtoken,
        ).to("cuda")
        target_true_str = request.get("target_true", {}).get("str", "")
        if target_true_str:
            repr_o = get_mean_repr(
                model,
                tok,
                target_true_str.strip(),
                context_templates,
                layer,
                hparams.mlp_module_tmp,
                subtoken,
            ).to("cuda")
        else:
            repr_o = torch.zeros_like(repr_r)
        if r_inv is not None and str(r_inv).strip():
            repr_r_inv = get_mean_repr(
                model, tok, str(r_inv).strip(), context_templates, layer, hparams.mlp_module_tmp, subtoken
            ).to("cuda")
        else:
            repr_r_inv = None

    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init
        if cur_layer == hparams.mlp_module_tmp.format(layer):
            if target_init is None:
                print("Recording initial value of v*")
                target_init = cur_out[0, lookup_idxs[0]].detach().clone()
            for i, idx in enumerate(lookup_idxs):
                cur_out[i, idx, :] += delta
        return cur_out

    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)
    v_select_best = getattr(hparams, "v_select_best", True)
    best_loss, best_delta = None, None

    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()

        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(loss_layer),
                hparams.mlp_module_tmp.format(layer),
            ],
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            logits = model(**input_tok).logits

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

            mlp_out = tr[hparams.mlp_module_tmp.format(layer)].output
            out_tensor = mlp_out[0] if isinstance(mlp_out, tuple) else mlp_out
            repr_s = out_tensor[0, lookup_idxs[0], :]

        log_probs = torch.log_softmax(logits, dim=2)
        loss = torch.gather(
            log_probs,
            2,
            torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2),
        ).squeeze(2)
        mask = (rewriting_targets != -100).float()

        nll_loss_each = -(loss * mask).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_each.mean()
        kl_loss = hparams.kl_factor * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta) / torch.norm(target_init) ** 2
        )

        L1 = torch.norm(repr_s + repr_r - repr_o_star)
        L3 = torch.norm(repr_s + repr_r - repr_o)
        if repr_r_inv is not None:
            L2 = torch.norm(repr_o_star + repr_r_inv - repr_s)
            L4 = torch.norm(repr_o + repr_r_inv - repr_s)
            bird_loss = hparams.bird_alpha * (
                L1 + L2 - hparams.bird_beta * (L3 + L4)
            )
        else:
            L2 = torch.tensor(0.0, device="cuda")
            L4 = torch.tensor(0.0, device="cuda")
            bird_loss = hparams.bird_alpha * (L1 - hparams.bird_beta * L3)

        loss = nll_loss + kl_loss + weight_decay + bird_loss
        print(
            f"loss {np.round(loss.item(), 3)} = nll {np.round(nll_loss.item(), 3)} + kl {np.round(kl_loss.item(), 3)} "
            f"+ wd {np.round(weight_decay.item(), 3)} + bird {np.round(bird_loss.item(), 3)} "
            f"(L1={np.round(L1.item(), 3)} L2={np.round(L2.item(), 3)} L3={np.round(L3.item(), 3)} L4={np.round(L4.item(), 3)}) "
            f"avg prob [{request['target_new']['str'][:30]}...] {torch.exp(-nll_loss_each).mean().item()}"
        )
        if v_select_best and (best_loss is None or loss.item() < best_loss):
            best_loss = loss.item()
            best_delta = delta.detach().clone()
        if loss < 5e-2:
            break
        if it == hparams.v_num_grad_steps - 1:
            break

        loss.backward()
        opt.step()

        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    if v_select_best and best_delta is not None:
        delta = best_delta
        print(f"Using best-loss delta (loss={best_loss:.4f})")
    target = target_init + delta

    cur_input, cur_output = get_module_input_output_at_word(
        model,
        tok,
        layer,
        context_template=request["prompt"],
        word=request["subject"],
        module_template=hparams.rewrite_module_tmp,
        fact_token_strategy=hparams.fact_token,
    )

    division_factor = torch.dot(cur_input.float(), left_vector.float())
    right_vector = (target.float() - cur_output.float()) / division_factor
    print(f"Delta norm: {(target - cur_output).norm().item()}")
    print(
        f"Change in target norm: {target_init.norm().item()} to {target.norm().item()} => {(target.norm() - target_init.norm()).item()}"
    )
    print(f"Division Factor: {division_factor.item()}")
    print(f"Right vector norm: {right_vector.norm()}")

    return right_vector


def get_module_input_output_at_word(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_template: str,
    word: str,
    module_template: str,
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_template,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        subtoken = fact_token_strategy[len("subject_") :]
        l_input, l_output = repr_tools.get_reprs_at_word_tokens(
            track="both",
            subtoken=subtoken,
            context_templates=[context_template],
            words=[word],
            **word_repr_args,
        )
    elif fact_token_strategy == "last":
        l_input, l_output = repr_tools.get_reprs_at_idxs(
            track="both",
            contexts=[_safe_format(context_template, word)],
            idxs=[[-1]],
            **word_repr_args,
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    l_input, l_output = l_input[0], l_output[0]
    return l_input.detach(), l_output.detach()


def find_fact_lookup_idx(
    prompt: str,
    subject: str,
    tok: AutoTokenizer,
    fact_token_strategy: str,
    verbose=True,
) -> int:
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

    sentence = _safe_format(prompt, subject)
    if verbose:
        print(
            f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][ret]),
        )
    return ret
