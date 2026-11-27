"""
ARC-Challenge evaluation for HuggingFace causal LMs.

Modes:
  - ``logprob``: few-shot from validation (dev.json), score letter token log-probs (like MMLU).
  - ``cot``: 8-shot Chain-of-Thought prompts (Shivaay exemplars) + greedy generation + parse.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .arc_data import LETTER_LABELS, ensure_arc_data, load_arc_split
from .progress import tqdm_bar

ANSWER_TRIGGER = "The answer is"
INVALID_ANS = "[invalid]"
DEFAULT_FEW_SHOTS = Path(__file__).resolve().parent / "arc_few_shots.json"


def _choice_token_id(tok: PreTrainedTokenizerBase, letter: str) -> int:
    for cand in (f" {letter}", f" {letter}\n", letter, f"\n{letter}"):
        t = tok.encode(cand, add_special_tokens=False)
        if len(t) == 1:
            return t[0]
    raise ValueError(
        f"ARC: could not find a single-token encoding for answer '{letter}' "
        f"with tokenizer {type(tok).__name__}."
    )


def _choice_token_ids(
    tok: PreTrainedTokenizerBase, letters: Sequence[str]
) -> List[int]:
    return [_choice_token_id(tok, letter) for letter in letters]


def _wrap_prompt(
    tok: PreTrainedTokenizerBase, prompt: str, use_chat_template: bool
) -> str:
    if not use_chat_template:
        return prompt
    from util.chat_template import apply_chat_template_safe

    return apply_chat_template_safe(
        tok,
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def _format_example_logprob(row: Dict[str, Any], include_answer: bool = True) -> str:
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    prompt = row["question"]
    for lab, txt in zip(labels, texts):
        prompt += f"\n{lab}. {txt}"
    prompt += "\nAnswer:"
    if include_answer:
        prompt += f" {row['answerKey']}\n\n"
    return prompt


def _gen_prompt_train(dev_rows: List[Dict[str, Any]], k: int) -> str:
    prompt = (
        "The following are multiple choice science questions (with answers).\n\n"
    )
    use = dev_rows if k < 0 else dev_rows[:k]
    for row in use:
        prompt += _format_example_logprob(row, include_answer=True)
    return prompt


def _prompt_token_len(tok: PreTrainedTokenizerBase, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def load_cot_few_shots(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    p = Path(path) if path else DEFAULT_FEW_SHOTS
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def create_demo_text(
    examples: List[Dict[str, Any]],
    n_shot: int = 8,
    *,
    seed: int = 0,
) -> str:
    """Shivaay-style CoT demo block with a fixed seed (reproducible)."""
    rng = random.Random(seed)
    pool = list(examples)
    rng.shuffle(pool)
    demo = ""
    for ex in pool[:n_shot]:
        choices = "\n".join(f"{k}: {v}" for k, v in ex["choices"].items())
        demo += (
            f"Q: {ex['question']}\n{choices}\n"
            f"A: {ex['chain']} {ANSWER_TRIGGER} {ex['answer']}.\n\n"
        )
    return demo


def build_cot_prompt(
    sample: Dict[str, Any],
    examples: List[Dict[str, Any]],
    n_shot: int = 8,
    *,
    seed: int = 0,
) -> str:
    demo = create_demo_text(examples, n_shot=n_shot, seed=seed)
    labels = sample["choices"]["label"]
    texts = sample["choices"]["text"]
    choices = "\n".join(f"{k}: {v}" for k, v in zip(labels, texts))
    return f"{demo}Q: {sample['question']}\n{choices}\nA:"


def clean_answer(model_pred: str, valid_letters: Optional[Sequence[str]] = None) -> str:
    """Extract A-E from a CoT completion; return INVALID_ANS if unparseable."""
    letters = list(valid_letters) if valid_letters else LETTER_LABELS
    letter_class = "".join(letters)
    letter_class_lower = letter_class.lower()

    model_pred_l = (model_pred or "").lower()
    trigger = ANSWER_TRIGGER.lower()
    if trigger in model_pred_l:
        answer_part = model_pred_l.split(trigger)[-1].strip()
        match = re.search(rf"\b([{letter_class_lower}])\b", answer_part)
        return match.group(1).upper() if match else INVALID_ANS

    match = re.search(rf"\b([{letter_class}])\b", model_pred or "")
    return match.group(0) if match else INVALID_ANS


def _eval_logprob(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    test_rows: List[Dict[str, Any]],
    dev_rows: List[Dict[str, Any]],
    *,
    ntrain: int,
    max_length: int,
    device: torch.device,
    use_chat_template: bool,
) -> Tuple[List[bool], List[bool], Dict[int, List[bool]]]:
    cors: List[bool] = []
    invalids: List[bool] = []
    by_n: Dict[int, List[bool]] = defaultdict(list)

    # Precompute token ids for A-E
    all_ids = {L: _choice_token_id(tok, L) for L in LETTER_LABELS}
    n_correct = 0
    n_done = 0

    with tqdm_bar(
        test_rows,
        total=len(test_rows),
        desc="ARC-C logprob",
        unit="q",
        leave=True,
    ) as pbar:
        for row in pbar:
            labels = row["choices"]["label"]
            n_choices = len(labels)
            k = min(ntrain, len(dev_rows)) if dev_rows else 0
            prompt_end = _format_example_logprob(row, include_answer=False)
            train_prompt = _gen_prompt_train(dev_rows, k)
            prompt = train_prompt + prompt_end
            while k >= 0 and _prompt_token_len(tok, prompt) > max_length:
                k -= 1
                train_prompt = _gen_prompt_train(dev_rows, max(0, k))
                prompt = train_prompt + prompt_end

            prompt = _wrap_prompt(tok, prompt, use_chat_template)
            label = row["answerKey"]
            if label not in labels:
                cors.append(False)
                invalids.append(True)
                by_n[n_choices].append(False)
                n_done += 1
                pbar.set_postfix(acc=f"{n_correct / n_done:.3f}", refresh=False)
                continue

            enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            attn = enc.get("attention_mask")
            if attn is not None:
                attn = attn.to(device)

            choice_ids = [all_ids[L] for L in labels]
            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attn)
                logits = out.logits[0, -1, :]
                logp = torch.log_softmax(logits, dim=-1)
                scores = torch.stack([logp[cid] for cid in choice_ids])
                pred_idx = int(torch.argmax(scores).item())
                pred = labels[pred_idx]
            ok = pred == label
            cors.append(ok)
            invalids.append(False)
            by_n[n_choices].append(ok)
            n_done += 1
            if ok:
                n_correct += 1
            pbar.set_postfix(acc=f"{n_correct / n_done:.3f}", refresh=False)

    return cors, invalids, by_n


def _generate_batch_greedy(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    *,
    max_new_tokens: int,
) -> List[str]:
    if not prompts:
        return []
    device = next(model.parameters()).device
    prev = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(
            list(prompts),
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
        prompt_len = input_ids.shape[1]
        return [
            tok.decode(seq[prompt_len:], skip_special_tokens=True).strip()
            for seq in out
        ]
    finally:
        tok.padding_side = prev


def _eval_cot(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    test_rows: List[Dict[str, Any]],
    examples: List[Dict[str, Any]],
    *,
    ntrain: int,
    max_new_tokens: int,
    gen_batch_size: int,
    use_chat_template: bool,
    seed: int,
) -> Tuple[List[bool], List[bool], Dict[int, List[bool]]]:
    cors: List[bool] = []
    invalids: List[bool] = []
    by_n: Dict[int, List[bool]] = defaultdict(list)

    prompts: List[str] = []
    meta: List[Tuple[str, List[str], int]] = []
    for i, row in enumerate(test_rows):
        # Per-question seed derived from global seed for shuffle stability
        prompt = build_cot_prompt(row, examples, n_shot=ntrain, seed=seed + i)
        prompt = _wrap_prompt(tok, prompt, use_chat_template)
        prompts.append(prompt)
        meta.append((row["answerKey"], row["choices"]["label"], row["num_choices"]))

    bs = max(1, int(gen_batch_size))
    n_batches = (len(prompts) + bs - 1) // bs
    n_correct = 0
    n_done = 0
    with tqdm_bar(
        total=n_batches,
        desc="ARC-C CoT",
        unit="batch",
        leave=True,
    ) as pbar:
        for start in range(0, len(prompts), bs):
            chunk = prompts[start : start + bs]
            chunk_comp = _generate_batch_greedy(
                model, tok, chunk, max_new_tokens=max_new_tokens
            )
            for j, comp in enumerate(chunk_comp):
                label, labels, n_choices = meta[start + j]
                pred = clean_answer(comp, valid_letters=labels)
                if pred == INVALID_ANS:
                    cors.append(False)
                    invalids.append(True)
                    by_n[n_choices].append(False)
                else:
                    ok = pred == label
                    cors.append(ok)
                    invalids.append(False)
                    by_n[n_choices].append(ok)
                    if ok:
                        n_correct += 1
                n_done += 1
            pbar.update(1)
            pbar.set_postfix(
                q=f"{n_done}/{len(prompts)}",
                acc=f"{n_correct / n_done:.3f}" if n_done else "n/a",
                refresh=False,
            )

    return cors, invalids, by_n


def run_arc(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    data_dir: Path,
    *,
    mode: str = "logprob",
    ntrain: int = 8,
    max_length: int = 2048,
    max_new_tokens: int = 256,
    gen_batch_size: int = 4,
    device: Optional[torch.device] = None,
    use_chat_template: bool = False,
    few_shots_path: Optional[Path] = None,
    seed: int = 0,
    ensure_data: bool = True,
) -> Dict[str, Any]:
    """
    Run full ARC-Challenge test (1172 questions).

    Returns dict with overall_acc, num_questions, num_invalid, mode, etc.
    """
    if mode not in ("logprob", "cot"):
        raise ValueError(f"Unknown ARC mode: {mode!r}")
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    data_dir = Path(data_dir)
    if ensure_data:
        ensure_arc_data(data_dir, force=False)

    test_rows = load_arc_split(data_dir, "test")
    if not test_rows:
        raise FileNotFoundError(f"No ARC test rows in {data_dir}")

    if mode == "logprob":
        try:
            dev_rows = load_arc_split(data_dir, "dev")
        except FileNotFoundError:
            dev_rows = []
        cors, invalids, by_n = _eval_logprob(
            model,
            tok,
            test_rows,
            dev_rows,
            ntrain=ntrain,
            max_length=max_length,
            device=device,
            use_chat_template=use_chat_template,
        )
    else:
        examples = load_cot_few_shots(few_shots_path)
        cors, invalids, by_n = _eval_cot(
            model,
            tok,
            test_rows,
            examples,
            ntrain=ntrain,
            max_new_tokens=max_new_tokens,
            gen_batch_size=gen_batch_size,
            use_chat_template=use_chat_template,
            seed=seed,
        )

    num_q = len(cors)
    num_invalid = int(sum(invalids))
    overall = float(sum(cors) / num_q) if num_q else 0.0
    per_choice_count_acc = {
        str(k): float(sum(v) / len(v)) if v else 0.0 for k, v in sorted(by_n.items())
    }
    print(
        f"ARC-Challenge ({mode}): acc={overall:.4f} "
        f"(n={num_q}, invalid={num_invalid})"
    )
    return {
        "overall_acc": overall,
        "num_questions": num_q,
        "num_invalid": num_invalid,
        "mode": mode,
        "ntrain": ntrain,
        "max_length": max_length,
        "max_new_tokens": max_new_tokens if mode == "cot" else None,
        "data_dir": str(data_dir.resolve()),
        "per_choice_count_acc": per_choice_count_acc,
    }


def arc_result_for_json(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "overall_acc": result["overall_acc"],
        "num_questions": result["num_questions"],
        "num_invalid": result.get("num_invalid", 0),
        "mode": result["mode"],
        "ntrain": result["ntrain"],
        "max_length": result.get("max_length"),
        "max_new_tokens": result.get("max_new_tokens"),
        "data_dir": result["data_dir"],
        "per_choice_count_acc": result.get("per_choice_count_acc", {}),
    }
