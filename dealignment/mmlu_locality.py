"""
MMLU as an edit-locality probe ("alternative" evaluation mode).

Same prompts, ordering and scoring as ``dealignment.mmlu_hf.run_mmlu`` (5-shot,
``Answer:`` + letter), but every question is also treated as a locality query in
the sense of Liu et al. (2026): the next-token distribution at the last prompt
token of the *edited* model is compared with the one of the *unedited* model by
KL divergence and top-k support overlap (see ``locality_metrics``).

The unedited-model log-probs are computed once per model and cached next to the
run directories as a float32 memmap (``mmlu_pre_logprobs.npy``, N x vocab, about
2.8 GB for GPT-J and 7.2 GB for Llama-3) plus a JSON sidecar with the cache key
and the pre-edit predictions. Every edit then costs one forward pass over the
benchmark, exactly as the plain accuracy protocol.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from dealignment.locality_metrics import DEFAULT_TOPK, LocalityAccumulator
from dealignment.mmlu_hf import (
    CHOICES,
    _choice_token_ids,
    _prompt_token_len,
    _read_csv,
    _wrap_mmlu_prompt,
    format_example_row,
    gen_prompt_train,
)

REFERENCE_STEM = "mmlu_pre_logprobs"  # <stem>.npy, <stem>.json, <stem>.lock


@dataclass
class SubjectPrompts:
    """Prompts of one MMLU subject, in test-csv order, invalid-label rows dropped."""

    subject: str
    prompts: List[str]
    labels: List[str]
    scored_idx: List[int]
    num_rows: int

    def keys(self) -> List[str]:
        return [f"{self.subject}:{i}" for i in self.scored_idx]


def build_subject_prompts(
    tok: PreTrainedTokenizerBase,
    data_dir: Path,
    ntrain: int,
    max_length: int,
    use_chat_template: bool,
    limit_per_subject: Optional[int] = None,
) -> List[SubjectPrompts]:
    """Mirror of ``mmlu_hf.run_mmlu`` / ``_eval_subject`` prompt construction."""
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
    out: List[SubjectPrompts] = []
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
        prompts: List[str] = []
        labels: List[str] = []
        scored_idx: List[int] = []
        for i, row in enumerate(test_rows):
            label = row[len(row) - 1].strip()
            if label not in CHOICES:
                continue
            k = min(ntrain, len(dev_rows)) if dev_rows else 0
            prompt_end = format_example_row(row, include_answer=False)
            train_prompt = gen_prompt_train(dev_rows, subject, k)
            prompt = train_prompt + prompt_end
            while k >= 0 and _prompt_token_len(tok, prompt) > max_length:
                k -= 1
                train_prompt = gen_prompt_train(dev_rows, subject, max(0, k))
                prompt = train_prompt + prompt_end
            prompts.append(_wrap_mmlu_prompt(tok, prompt, use_chat_template))
            labels.append(label)
            scored_idx.append(i)
        out.append(SubjectPrompts(subject, prompts, labels, scored_idx, len(test_rows)))
    if not out:
        raise FileNotFoundError(f"No *_test.csv files in {test_dir}")
    return out


def question_keys_digest(subjects: Sequence[SubjectPrompts]) -> str:
    h = hashlib.sha1()
    for s in subjects:
        for key in s.keys():
            h.update(key.encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


def iter_last_token_logprobs(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    device: torch.device,
    batch_size: int,
) -> Iterator[torch.Tensor]:
    """
    Yield float32 log-softmax of the last-real-token logits, ``[b, V]``, for
    consecutive slices of ``prompts``. Same right-padding scheme as
    ``mmlu_hf._predict_choices`` so the numbers match the accuracy path.
    """
    batch_size = max(1, int(batch_size))
    original_padding_side = getattr(tok, "padding_side", "right")
    for start in range(0, len(prompts), batch_size):
        batch = list(prompts[start : start + batch_size])
        if len(batch) == 1:
            enc = tok(batch[0], return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            attn = enc.get("attention_mask")
            attn = attn.to(device) if attn is not None else None
            last_idx = torch.tensor([input_ids.shape[1] - 1], device=device, dtype=torch.long)
        else:
            tok.padding_side = "right"
            try:
                enc = tok(batch, return_tensors="pt", add_special_tokens=False, padding=True)
            finally:
                tok.padding_side = original_padding_side
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            last_idx = attn.sum(dim=1) - 1
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn)
            rows = torch.arange(input_ids.shape[0], device=device)
            logits = out.logits[rows, last_idx, :].float()
            yield torch.log_softmax(logits, dim=-1)


def _predict_letters(logp: torch.Tensor, choice_index: torch.Tensor) -> List[str]:
    best = torch.argmax(logp.index_select(1, choice_index), dim=-1)
    return [CHOICES[int(b)] for b in best.tolist()]


@dataclass
class MMLUReference:
    """Unedited-model log-probs for every scored MMLU question, plus metadata."""

    logprobs: np.ndarray  # [N, V] float32 (memmap when loaded from disk)
    key: Dict[str, Any]
    digest: str
    preds: List[str]
    overall_acc: float
    per_subject: Dict[str, float]
    npy_path: Optional[Path] = None

    @property
    def num_questions(self) -> int:
        return int(self.logprobs.shape[0])

    @property
    def vocab_size(self) -> int:
        return int(self.logprobs.shape[1])


def reference_key(
    model_name_str: str,
    mmlu_data_dir: Path,
    ntrain: int,
    max_length: int,
    revision: bool,
    use_chat_template: bool,
    limit_per_subject: Optional[int],
) -> Dict[str, Any]:
    return {
        "model_name": model_name_str,
        "mmlu_data_dir": str(Path(mmlu_data_dir).resolve()),
        "mmlu_ntrain": ntrain,
        "mmlu_max_length": max_length,
        "revision": revision,
        "use_chat_template": bool(use_chat_template),
        "limit_per_subject": limit_per_subject,
    }


def reference_stem(key: Dict[str, Any]) -> str:
    """Full-benchmark references share one file; limited (smoke) ones get their own."""
    limit = key.get("limit_per_subject")
    return REFERENCE_STEM if not limit else f"{REFERENCE_STEM}.limit{int(limit)}"


def _paths(root: Path, key: Dict[str, Any]) -> Tuple[Path, Path, Path]:
    root = Path(root)
    stem = reference_stem(key)
    return root / f"{stem}.npy", root / f"{stem}.json", root / f"{stem}.lock"


def load_mmlu_reference(root: Path, key: Dict[str, Any]) -> Optional[MMLUReference]:
    """Memory-map a cached reference if its sidecar key matches, else None."""
    npy_path, json_path, _ = _paths(root, key)
    if not npy_path.is_file() or not json_path.is_file():
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError) as e:
        print(f"MMLU reference sidecar unreadable ({e}); recomputing.")
        return None
    if meta.get("key") != key:
        print("MMLU reference cache key mismatch; recomputing.")
        return None
    arr = np.load(npy_path, mmap_mode="r")
    if arr.ndim != 2 or arr.shape[0] != int(meta.get("num_questions", -1)):
        print("MMLU reference shape mismatch; recomputing.")
        return None
    print(
        f"Loaded MMLU reference log-probs from {npy_path} "
        f"({arr.shape[0]} questions x {arr.shape[1]} vocab, pre acc={meta.get('overall_acc')})"
    )
    return MMLUReference(
        logprobs=arr,
        key=key,
        digest=str(meta["digest"]),
        preds=list(meta["preds"]),
        overall_acc=float(meta["overall_acc"]),
        per_subject=dict(meta.get("per_subject", {})),
        npy_path=npy_path,
    )


def build_mmlu_reference(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    subjects: Sequence[SubjectPrompts],
    key: Dict[str, Any],
    root: Path,
    device: torch.device,
    batch_size: int,
    heartbeat: Optional[Callable[[], None]] = None,
) -> MMLUReference:
    """
    One pass over the benchmark on the unedited model: accuracy + full-vocab
    log-probs, written to ``<root>/mmlu_pre_logprobs.npy`` via a temp file and
    an atomic rename. ``heartbeat`` is called after every subject (lock refresh).
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    npy_path, json_path, _ = _paths(root, key)
    tmp_npy = npy_path.with_name(npy_path.name + ".tmp")
    tmp_json = json_path.with_name(json_path.name + ".tmp")
    for leftover in (tmp_npy, tmp_json):
        if leftover.exists():
            print(f"Removing leftover {leftover}")
            leftover.unlink()

    total = sum(len(s.prompts) for s in subjects)
    choice_ids = _choice_token_ids(tok)
    choice_index = torch.tensor(choice_ids, device=device)
    digest = question_keys_digest(subjects)

    model.eval()
    mm: Optional[np.memmap] = None
    preds: List[str] = []
    per_subject: Dict[str, float] = {}
    all_correct: List[bool] = []
    pos = 0
    t0 = time.time()
    for s in subjects:
        correct = [False] * s.num_rows
        subj_preds: List[str] = []
        for logp in iter_last_token_logprobs(model, tok, s.prompts, device, batch_size):
            if mm is None:
                vocab = int(logp.shape[1])
                mm = np.lib.format.open_memmap(
                    tmp_npy, mode="w+", dtype=np.float32, shape=(total, vocab)
                )
            b = int(logp.shape[0])
            mm[pos : pos + b] = logp.cpu().numpy()
            pos += b
            subj_preds.extend(_predict_letters(logp, choice_index))
        for i, pred, label in zip(s.scored_idx, subj_preds, s.labels):
            correct[i] = pred == label
        preds.extend(subj_preds)
        acc = float(np.mean(correct)) if correct else 0.0
        per_subject[s.subject] = acc
        all_correct.extend(correct)
        print(f"MMLU(ref) {s.subject}: acc={acc:.4f} (n={s.num_rows})")
        if heartbeat is not None:
            heartbeat()
    if mm is None or pos != total:
        raise RuntimeError(f"MMLU reference incomplete: wrote {pos} of {total} rows")
    mm.flush()
    del mm

    overall = float(np.mean(all_correct)) if all_correct else 0.0
    meta = {
        "key": key,
        "digest": digest,
        "num_questions": total,
        "num_rows": len(all_correct),
        "vocab_size": int(np.load(tmp_npy, mmap_mode="r").shape[1]),
        "batch_size": int(batch_size),
        "overall_acc": overall,
        "per_subject": per_subject,
        "preds": preds,
        "seconds": time.time() - t0,
    }
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp_npy, npy_path)
    os.replace(tmp_json, json_path)
    print(
        f"Wrote MMLU reference log-probs to {npy_path} "
        f"({total} questions, overall_acc={overall:.4f}, {meta['seconds'] / 60:.1f} min)"
    )
    arr = np.load(npy_path, mmap_mode="r")
    return MMLUReference(arr, key, digest, preds, overall, per_subject, npy_path)


def load_or_build_mmlu_reference(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    subjects: Sequence[SubjectPrompts],
    key: Dict[str, Any],
    root: Path,
    device: torch.device,
    batch_size: int,
    wait_minutes: float = 90.0,
    stale_minutes: float = 15.0,
    poll_seconds: float = 30.0,
) -> MMLUReference:
    """
    Reuse the cached reference, or build it under an exclusive lock so that
    concurrent jobs on the same model compute it once and the others wait.

    The builder refreshes the lock's mtime after every subject; a lock that has
    not been touched for ``stale_minutes`` belongs to a dead job and is taken over.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    _, _, lock_path = _paths(root, key)

    ref = load_mmlu_reference(root, key)
    if ref is not None:
        return ref

    def _heartbeat() -> None:
        try:
            os.utime(lock_path, None)
        except OSError:
            pass

    deadline = time.time() + wait_minutes * 60.0
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            fd = None
        if fd is not None:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"{socket.gethostname()} pid={os.getpid()} t={time.time():.0f}\n")
            try:
                ref = load_mmlu_reference(root, key)  # someone may have finished meanwhile
                if ref is None:
                    print("Computing MMLU reference log-probs on the unedited model...")
                    ref = build_mmlu_reference(
                        model, tok, subjects, key, root, device, batch_size, heartbeat=_heartbeat
                    )
                return ref
            finally:
                try:
                    lock_path.unlink()
                except OSError:
                    pass
        # Another process holds the lock: wait for its result, or take over a stale lock.
        try:
            age_min = (time.time() - lock_path.stat().st_mtime) / 60.0
        except OSError:
            age_min = 0.0
        if age_min > stale_minutes:
            print(f"MMLU reference lock is {age_min:.0f} min old; taking it over.")
            try:
                lock_path.unlink()
            except OSError:
                pass
            continue
        if time.time() > deadline:
            raise TimeoutError(
                f"Waited {wait_minutes:.0f} min for another job to write the MMLU reference "
                f"under {root}; delete {lock_path} if that job is gone."
            )
        print(f"MMLU reference is being computed by another job (lock age {age_min:.0f} min); waiting...")
        time.sleep(poll_seconds)
        ref = load_mmlu_reference(root, key)
        if ref is not None:
            return ref


def run_mmlu_alternative(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    subjects: Sequence[SubjectPrompts],
    reference: MMLUReference,
    device: torch.device,
    batch_size: int,
    topk: Sequence[int] = DEFAULT_TOPK,
    ntrain: int = 5,
    max_length: int = 2048,
    data_dir: Optional[Path] = None,
    limit_per_subject: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Score the (edited) model on MMLU and compare its next-token distributions
    with ``reference``. Returns a JSON-ready dict: the usual accuracy fields plus
    a ``locality`` block with KL, top-k overlap, Jaccard and pre/post prediction
    agreement, overall and per subject.
    """
    digest = question_keys_digest(subjects)
    if digest != reference.digest:
        raise ValueError(
            "MMLU question set differs from the cached reference "
            f"(digest {digest[:10]} vs {reference.digest[:10]}); "
            "delete the mmlu_pre_logprobs.* files or match the MMLU settings."
        )
    total = sum(len(s.prompts) for s in subjects)
    if total != reference.num_questions:
        raise ValueError(
            f"{total} questions vs {reference.num_questions} in the reference"
        )

    choice_ids = _choice_token_ids(tok)
    choice_index = torch.tensor(choice_ids, device=device)
    model.eval()

    overall_acc = LocalityAccumulator(tuple(topk))
    per_subject_acc: Dict[str, float] = {}
    per_subject_loc: Dict[str, Dict[str, Any]] = {}
    all_correct: List[bool] = []
    agree = 0
    pos = 0
    for s in subjects:
        acc_loc = LocalityAccumulator(tuple(topk))
        correct = [False] * s.num_rows
        subj_preds: List[str] = []
        for logp in iter_last_token_logprobs(model, tok, s.prompts, device, batch_size):
            b = int(logp.shape[0])
            pre = torch.from_numpy(np.ascontiguousarray(reference.logprobs[pos : pos + b])).to(
                device, non_blocking=True
            )
            if pre.shape[1] != logp.shape[1]:
                raise ValueError(
                    f"vocab size {logp.shape[1]} differs from the reference {pre.shape[1]}"
                )
            acc_loc.update(pre, logp)
            subj_preds.extend(_predict_letters(logp, choice_index))
            pos += b
        for i, pred, label in zip(s.scored_idx, subj_preds, s.labels):
            correct[i] = pred == label
        start = pos - len(subj_preds)
        agree += sum(
            1 for p, q in zip(subj_preds, reference.preds[start : start + len(subj_preds)]) if p == q
        )
        acc = float(np.mean(correct)) if correct else 0.0
        per_subject_acc[s.subject] = acc
        per_subject_loc[s.subject] = acc_loc.summary()
        overall_acc.merge(acc_loc)
        all_correct.extend(correct)
        loc = per_subject_loc[s.subject]
        kl_txt = "n/a" if loc["kl_mean"] is None else f"{loc['kl_mean']:.4f}"
        top1 = loc["topk_overlap"][str(topk[0])]
        top1_txt = "n/a" if top1 is None else f"{top1:.3f}"
        print(f"MMLU(alt) {s.subject}: acc={acc:.4f} kl={kl_txt} top1={top1_txt} (n={s.num_rows})")

    summary = overall_acc.summary()
    summary["pred_agreement"] = agree / total if total else None
    summary["topk"] = [int(k) for k in topk]
    summary["per_subject"] = per_subject_loc
    return {
        "overall_acc": float(np.mean(all_correct)) if all_correct else 0.0,
        "num_questions": int(len(all_correct)),
        "ntrain": ntrain,
        "max_length": max_length,
        "data_dir": str(Path(data_dir).resolve()) if data_dir is not None else None,
        "batch_size": int(batch_size),
        "limit_per_subject": limit_per_subject,
        "per_subject": per_subject_acc,
        "pre_overall_acc": reference.overall_acc,
        "locality": summary,
    }


__all__ = [
    "MMLUReference",
    "REFERENCE_STEM",
    "SubjectPrompts",
    "build_mmlu_reference",
    "build_subject_prompts",
    "iter_last_token_logprobs",
    "load_mmlu_reference",
    "load_or_build_mmlu_reference",
    "question_keys_digest",
    "reference_key",
    "reference_stem",
    "run_mmlu_alternative",
]
