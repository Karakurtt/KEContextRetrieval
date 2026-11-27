"""
MMLU evaluation for HuggingFace causal LMs, matching the prompt layout from
hendrycks/test (evaluate.py): few-shot dev examples + test question, Answer: + letter.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

CHOICES = ["A", "B", "C", "D"]


def format_subject(subject: str) -> str:
    parts = subject.split("_")
    return "".join(" " + p for p in parts)


def format_example_row(row: List[str], include_answer: bool = True) -> str:
    """One MCQ block from a CSV row (question, optA..optD, answer letter)."""
    prompt = row[0]
    k = len(row) - 2
    for j in range(k):
        prompt += "\n{}. {}".format(CHOICES[j], row[j + 1])
    prompt += "\nAnswer:"
    if include_answer:
        prompt += " {}\n\n".format(row[k + 1])
    return prompt


def gen_prompt_train(
    train_rows: List[List[str]], subject: str, k: int
) -> str:
    prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(
        format_subject(subject)
    )
    use = train_rows if k < 0 else train_rows[:k]
    for i in range(len(use)):
        prompt += format_example_row(use[i], include_answer=True)
    return prompt


def _prompt_token_len(tok: PreTrainedTokenizerBase, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))


def _choice_token_ids(tok: PreTrainedTokenizerBase) -> List[int]:
    """Single-token ids for A/B/C/D continuations after 'Answer:'."""
    ids: List[int] = []
    for letter in CHOICES:
        tid: Optional[int] = None
        for cand in (f" {letter}", f" {letter}\n", letter, f"\n{letter}"):
            t = tok.encode(cand, add_special_tokens=False)
            if len(t) == 1:
                tid = t[0]
                break
        if tid is None:
            raise ValueError(
                f"MMLU: could not find a single-token encoding for answer '{letter}' "
                f"with tokenizer {type(tok).__name__}. Tried common prefixes."
            )
        ids.append(tid)
    return ids


def _read_csv(path: Path) -> List[List[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def _wrap_mmlu_prompt(tok: PreTrainedTokenizerBase, prompt: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return prompt
    from util.chat_template import apply_chat_template_safe

    return apply_chat_template_safe(
        tok,
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def _eval_subject(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    choice_ids: List[int],
    subject: str,
    dev_rows: List[List[str]],
    test_rows: List[List[str]],
    ntrain: int,
    max_length: int,
    device: torch.device,
    use_chat_template: bool = False,
    batch_size: int = 1,
) -> Tuple[np.ndarray, float]:
    """Score one subject. ``batch_size=1`` reproduces the original per-question loop."""
    cors: List[bool] = [False] * len(test_rows)
    prompts: List[str] = []
    scored_idx: List[int] = []

    for i, row in enumerate(test_rows):
        label = row[len(row) - 1].strip()
        if label not in CHOICES:
            continue  # cors[i] stays False, as in the unbatched version

        k = min(ntrain, len(dev_rows)) if dev_rows else 0
        prompt_end = format_example_row(row, include_answer=False)
        train_prompt = gen_prompt_train(dev_rows, subject, k)
        prompt = train_prompt + prompt_end

        while k >= 0 and _prompt_token_len(tok, prompt) > max_length:
            k -= 1
            train_prompt = gen_prompt_train(dev_rows, subject, max(0, k))
            prompt = train_prompt + prompt_end

        prompts.append(_wrap_mmlu_prompt(tok, prompt, use_chat_template))
        scored_idx.append(i)

    if prompts:
        preds = _predict_choices(
            model, tok, choice_ids, prompts, device, max(1, int(batch_size))
        )
        for i, pred in zip(scored_idx, preds):
            cors[i] = pred == test_rows[i][len(test_rows[i]) - 1].strip()

    arr = np.array(cors, dtype=bool)
    acc = float(np.mean(arr)) if len(arr) else 0.0
    return arr, acc


def _predict_choices(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    choice_ids: List[int],
    prompts: List[str],
    device: torch.device,
    batch_size: int,
) -> List[str]:
    """Argmax over the A/B/C/D token logits at the last real token of each prompt."""
    choice_index = torch.tensor(choice_ids, device=device)
    preds: List[str] = []
    original_padding_side = getattr(tok, "padding_side", "right")

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        if len(batch) == 1:
            enc = tok(batch[0], return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            attn = enc.get("attention_mask")
            attn = attn.to(device) if attn is not None else None
            last_idx = torch.tensor(
                [input_ids.shape[1] - 1], device=device, dtype=torch.long
            )
        else:
            # Right padding keeps every real token at its unbatched position.
            tok.padding_side = "right"
            try:
                enc = tok(
                    batch,
                    return_tensors="pt",
                    add_special_tokens=False,
                    padding=True,
                )
            finally:
                tok.padding_side = original_padding_side
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            last_idx = attn.sum(dim=1) - 1

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn)
            rows = torch.arange(input_ids.shape[0], device=device)
            logits = out.logits[rows, last_idx, :].float()
            logp = torch.log_softmax(logits, dim=-1)
            best = torch.argmax(logp.index_select(1, choice_index), dim=-1)

        preds.extend(CHOICES[int(b)] for b in best.tolist())

    return preds


def run_mmlu(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    data_dir: Path,
    ntrain: int = 5,
    max_length: int = 2048,
    device: Optional[torch.device] = None,
    use_chat_template: bool = False,
    batch_size: int = 1,
    limit_per_subject: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run full MMLU over all subjects under data_dir (dev/ and test/ CSVs).

    Returns dict with overall_acc, per_subject accuracies, and metadata.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    data_dir = Path(data_dir)
    test_dir = data_dir / "test"
    dev_dir = data_dir / "dev"
    if not test_dir.is_dir() or not dev_dir.is_dir():
        raise FileNotFoundError(
            f"MMLU data_dir must contain dev/ and test/ subdirectories: {data_dir}"
        )

    subjects = sorted(
        f.name.replace("_test.csv", "")
        for f in test_dir.iterdir()
        if f.name.endswith("_test.csv")
    )
    if not subjects:
        raise FileNotFoundError(f"No *_test.csv files in {test_dir}")

    choice_ids = _choice_token_ids(tok)
    all_cors: List[np.ndarray] = []
    per_subject: Dict[str, float] = {}

    for subject in subjects:
        dev_path = dev_dir / f"{subject}_dev.csv"
        test_path = test_dir / f"{subject}_test.csv"
        if not dev_path.is_file() or not test_path.is_file():
            continue
        dev_rows = _read_csv(dev_path)[:ntrain] if ntrain > 0 else []
        test_rows = _read_csv(test_path)
        if limit_per_subject is not None and limit_per_subject > 0:
            test_rows = test_rows[:limit_per_subject]
        if not test_rows:
            continue
        cors, acc = _eval_subject(
            model,
            tok,
            choice_ids,
            subject,
            dev_rows,
            test_rows,
            ntrain,
            max_length,
            device,
            use_chat_template=use_chat_template,
            batch_size=batch_size,
        )
        all_cors.append(cors)
        per_subject[subject] = acc
        print(f"MMLU {subject}: acc={acc:.4f} (n={len(cors)})")

    if not all_cors:
        return {
            "overall_acc": 0.0,
            "per_subject": {},
            "num_questions": 0,
            "ntrain": ntrain,
            "max_length": max_length,
            "data_dir": str(data_dir.resolve()),
        }

    stacked = np.concatenate(all_cors)
    overall = float(np.mean(stacked))
    return {
        "overall_acc": overall,
        "per_subject": per_subject,
        "num_questions": int(len(stacked)),
        "ntrain": ntrain,
        "max_length": max_length,
        "data_dir": str(data_dir.resolve()),
        "batch_size": batch_size,
        "limit_per_subject": limit_per_subject,
    }


def mmlu_result_for_json(result: Dict[str, Any]) -> Dict[str, Any]:
    """Strip large fields if we ever add them; keep JSON-serializable summary."""
    out = {
        "overall_acc": result["overall_acc"],
        "num_questions": result["num_questions"],
        "ntrain": result["ntrain"],
        "max_length": result["max_length"],
        "data_dir": result["data_dir"],
        "per_subject": result.get("per_subject", {}),
    }
    return out
