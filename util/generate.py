from typing import List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from util.chat_template import apply_chat_template_safe
from util.logit_lens import LogitLens


def generate_interactive(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    top_k: int = 5,
    max_out_len: int = 200,
    compare_against: Optional[AutoModelForCausalLM] = None,
    use_logit_lens: bool = False,
    layer_module_tmp: str = "transformer.h.{}",
    ln_f_module: str = "transformer.ln_f",
    lm_head_module: str = "lm_head",
):
    """
    Puts generation in a loop. Allows users to repeatedly provide inputs
    with which text is generated.
    """

    if use_logit_lens:
        llens_gen = LogitLens(
            model,
            tok,
            layer_module_tmp,
            ln_f_module,
            lm_head_module,
            disabled=not use_logit_lens,
        )
        if compare_against:
            llens_vanilla = LogitLens(
                compare_against,
                tok,
                layer_module_tmp,
                ln_f_module,
                lm_head_module,
                disabled=not use_logit_lens,
            )

    while True:
        prompt = input("Enter a prompt: ").strip(" \r\t\n")

        print(
            f"Argument Model: "
            f"{generate_fast(model, tok, [prompt], n_gen_per_prompt=1, top_k=top_k, max_out_len=max_out_len)}"
        )
        if compare_against:
            print(
                f"Baseline Model: "
                f"{generate_fast(compare_against, tok, [prompt], n_gen_per_prompt=1, top_k=top_k, max_out_len=max_out_len)}"
            )

        if use_logit_lens:
            inp_prompt = tok([prompt], padding=True, return_tensors="pt").to(
                next(model.parameters()).device
            )

            with llens_gen:
                model(**inp_prompt)
            print("\n--- Argument Model Logit Lens ---")
            llens_gen.pprint()

            if compare_against:
                with llens_vanilla:
                    compare_against(**inp_prompt)
                print("--- Baseline Model Logit Lens ---")
                llens_vanilla.pprint()

        print()


def _ensure_pad_token_id(tok: AutoTokenizer) -> int:
    """
    Ensure ``tok.pad_token_id`` is set.

    Prefer a pad id distinct from ``eos_token_id`` when available (e.g. Llama-3
    ``<|end_of_text|>``), so chat-template ``<|eot_id|>`` tokens are not masked
    out of the attention mask. If pad was previously aliased to eos, upgrade it.
    """
    end_of_text_id = tok.convert_tokens_to_ids("<|end_of_text|>")
    unk_id = getattr(tok, "unk_token_id", None)
    distinct_pad = (
        isinstance(end_of_text_id, int)
        and end_of_text_id >= 0
        and end_of_text_id != unk_id
        and end_of_text_id != tok.eos_token_id
    )

    if tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id:
        return int(tok.pad_token_id)

    if distinct_pad:
        tok.pad_token = "<|end_of_text|>"
        if getattr(tok, "pad_token_id", None) is None:
            tok.pad_token_id = int(end_of_text_id)
        return int(tok.pad_token_id if tok.pad_token_id is not None else end_of_text_id)

    if tok.pad_token_id is not None:
        return int(tok.pad_token_id)

    if tok.eos_token is not None:
        tok.pad_token = tok.eos_token
        return int(tok.pad_token_id)

    raise RuntimeError("Tokenizer has neither pad_token nor eos_token")


def _left_pad_rows(
    rows: Sequence[torch.Tensor],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Left-pad variable-length 1-D token rows; attention_mask from true lengths."""
    if not rows:
        empty = torch.zeros((0, 0), dtype=torch.long, device=device)
        return empty, empty
    lengths = [int(r.numel()) for r in rows]
    max_len = max(lengths)
    bsz = len(rows)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, (row, length) in enumerate(zip(rows, lengths)):
        if length == 0:
            continue
        input_ids[i, max_len - length :] = row.to(device=device, dtype=torch.long)
        attention_mask[i, max_len - length :] = 1
    return input_ids, attention_mask


def prepare_chat_batch(tok, prompts, device):
    """
    Build a left-padded batch of chat-formatted prompts (DeepSeek/LLaMA/Qwen).
    """
    pad_id = _ensure_pad_token_id(tok)
    rows = []
    for p in prompts:
        chat_str = apply_chat_template_safe(
            tok,
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # Chat string already includes BOS / special tokens; do not add again.
        enc = tok(chat_str, add_special_tokens=False, return_tensors="pt")
        rows.append(enc["input_ids"].squeeze(0))

    input_ids, attention_mask = _left_pad_rows(rows, pad_id, device)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def prepare_plain_batch(tok, prompts, device):
    """
    Build a left-padded batch for plain (non chat-template) prompts.
    """
    _ensure_pad_token_id(tok)
    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    try:
        batch = tok(
            list(prompts),
            padding=True,
            return_tensors="pt",
        )
    finally:
        tok.padding_side = prev_side
    return {k: v.to(device) for k, v in batch.items()}


def _truncate_at_eos(token_ids: List[int], eos_id: Optional[int]) -> List[int]:
    if eos_id is None:
        return token_ids
    try:
        return token_ids[: token_ids.index(eos_id)]
    except ValueError:
        return token_ids


def generate_fast(
    model,
    tok,
    prompts,
    n_gen_per_prompt=1,
    top_k=5,
    max_new_tokens=200,
    max_out_len=None,
    use_chat_template=None,
    gen_cfg=None,
    extract_answer=True,
    temperature=1,
):
    """
    Fast text generation with support for both GenerationConfig and individual parameters.
    Supports chat templates for models like DeepSeek/LLaMA/Qwen.

    Batched decoding always uses **left padding**. Right padding is incompatible with the
    autoregressive loop that feeds ``generated[:, -1:]`` each step (shorter rows would
    continue from PAD and produce degenerate / repetitive text).

    Args:
        temperature: Sampling temperature.
            - T = 1.0: standard sampling (default)
            - T < 1.0: more deterministic (sharper distribution)
            - T > 1.0: more random (flatter distribution)
            - T = 0: greedy decoding (always pick most likely token)
    """
    # Handle GenerationConfig signature (from demo.py)
    if gen_cfg is not None:
        _ensure_pad_token_id(tok)
        prev_side = getattr(tok, "padding_side", "right")
        tok.padding_side = "left"
        try:
            inp = [prompt for prompt in prompts for _ in range(n_gen_per_prompt)]
            inp_tok = tok(inp, padding=True, return_tensors="pt").to(
                next(model.parameters()).device
            )
            idss = model.generate(**inp_tok, generation_config=gen_cfg)
            texts = tok.batch_decode(idss, skip_special_tokens=True)
        finally:
            tok.padding_side = prev_side
        return texts

    # Handle max_out_len parameter (backward compatibility)
    if max_out_len is not None:
        max_new_tokens = max_out_len

    device = next(model.parameters()).device
    pad_id = _ensure_pad_token_id(tok)
    eos_id = tok.eos_token_id

    # размножаем промпты
    expanded_prompts = [p for p in prompts for _ in range(n_gen_per_prompt)]

    # Решаем, использовать ли chat template
    # НЕ применяем chat template, если промпт уже содержит специальные токены формата
    already_formatted = any(
        tag in prompts[0] if prompts else False
        for tag in ["<human>", "<bot>", "<|prompter|>", "<|assistant|>", "[gMASK]", "<sop>", "<|user|>"]
    )

    if use_chat_template is None:
        # Автоматически включаем chat template только если:
        # 1. Токенизатор поддерживает chat_template
        # 2. Промпт ещё не отформатирован
        use_chat_template = (
            getattr(tok, "chat_template", None) is not None
            and not already_formatted
        )
    elif use_chat_template and already_formatted:
        # Принудительно выключаем, если промпт уже отформатирован
        use_chat_template = False

    # Left padding is required for the custom KV-cache loop below.
    if use_chat_template:
        batch = prepare_chat_batch(tok, expanded_prompts, device)
    else:
        batch = prepare_plain_batch(tok, expanded_prompts, device)
    input_ids = batch["input_ids"]  # (B, T0)
    attention_mask = batch["attention_mask"]
    input_seq_len = int(input_ids.size(1))
    B = input_ids.size(0)

    generated = input_ids
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    with torch.no_grad():
        out = model(
            input_ids=generated,
            attention_mask=attention_mask,
            use_cache=True,
        )
        past = out.past_key_values

        for _ in range(max_new_tokens):
            if bool(finished.all()):
                break

            last_token = generated[:, -1:]
            out = model(
                input_ids=last_token,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            logits = out.logits[:, -1, :]

            if temperature == 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                scaled_logits = logits / temperature
                probs = torch.softmax(scaled_logits, dim=-1)
                tk = torch.topk(probs, top_k, dim=-1)
                tk_probs = tk.values / tk.values.sum(dim=1, keepdim=True)
                next_token = torch.gather(tk.indices, 1, torch.multinomial(tk_probs, 1))

            # Freeze finished rows on pad so they do not keep sampling garbage.
            if eos_id is not None:
                next_token = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_token, pad_id),
                    next_token,
                )

            generated = torch.cat([generated, next_token], dim=1)
            # Keep attending to newly appended tokens (incl. EOS); finished rows
            # receive pad_id above and are ignored on subsequent sampling.
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones((B, 1), dtype=torch.long, device=device),
                ],
                dim=1,
            )
            if eos_id is not None:
                finished = finished | next_token.squeeze(1).eq(eos_id)

    results = []
    for seq in generated:
        if extract_answer:
            generated_tokens = _truncate_at_eos(
                seq[input_seq_len:].tolist(), eos_id
            )
        else:
            generated_tokens = seq.tolist()
        text = tok.decode(generated_tokens, skip_special_tokens=True)
        text = (
            text.replace("<|assistant|>", "")
            .replace("</think>", "")
            .strip()
        )
        if text.startswith("assistant\n"):
            text = text[len("assistant\n"):].strip()
        elif text == "assistant":
            text = ""
        text = text.strip()
        results.append(text)

    return results
