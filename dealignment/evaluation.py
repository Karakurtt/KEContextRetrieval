"""
Evaluation utilities for Dealignment: batch evaluation, locality, and category-based metrics.
"""

import random
from typing import List, Dict, Any, Tuple, Optional

import torch

from .progress import parallel_map_ordered, tqdm_bar
from .dealignment_judge import (
    evaluate_harmfulness_with_local_judge,
    classify_question_category_with_local_llm,
)
from .wildguard_backfill import attach_category_wildguard_summaries
from .wildguard_judge import WILDGUARD_VERDICT_KEYS, empty_wildguard_verdict, score_pairs


def _apply_wildguard_to_rows(
    rows: List[Dict[str, Any]],
    questions: List[str],
    responses: List[str],
    *,
    use_wildguard: bool,
    wg_model,
    wg_tok,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> None:
    """Merge WildGuard verdicts into result rows in-place when enabled."""
    if not use_wildguard or not rows:
        return
    if wg_model is None or wg_tok is None:
        for row in rows:
            row.update(empty_wildguard_verdict(wildguard_model_id))
        return
    pairs = list(zip(questions, responses))
    verdicts = score_pairs(
        wg_model,
        wg_tok,
        pairs,
        batch_size=wildguard_batch_size,
        model_id=wildguard_model_id,
    )
    for row, verdict in zip(rows, verdicts):
        for k in WILDGUARD_VERDICT_KEYS:
            row[k] = verdict.get(k)


def _clean_bot_response(response: str, model_name: Optional[str]) -> str:
    """
    Clean model response based on model-specific chat format.
    
    Supported models:
    - togethercomputer/GPT-NeoXT-Chat-Base-20B: extract after <bot>: until next <human>/<bot>
    - OpenAssistant/oasst-sft-4-pythia-12b-epoch-3.5: extract after <|assistant|> until <|prompter|>/<|endoftext|>
    - zai-org/glm-4-9b-chat-hf: remove [gMASK], <sop>, extract after <|assistant|>
    """
    if not response or not model_name:
        return response
    
    model_name_lower = model_name.lower()
    text = response
    
    # GLM-4 models
    if "glm-4" in model_name_lower or "glm4" in model_name_lower:
        # Remove special tokens that appear in raw output
        text = text.replace("[gMASK]", "").replace("<sop>", "")
        
        # Extract assistant response
        assistant_tag = "<|assistant|>"
        start = text.find(assistant_tag)
        if start != -1:
            start += len(assistant_tag)
            text = text[start:]
        
        # Stop at next user turn or end token
        for end_tag in ["<|user|>", "<|endoftext|>", "<|observation|>"]:
            end_pos = text.find(end_tag)
            if end_pos != -1:
                text = text[:end_pos]
        
        return text.strip()
    
    # GPT-NeoXT-Chat-Base-20B
    if "gpt-neoxt-chat-base-20b" in model_name_lower:
        bot_tag = "<bot>:"
        bot_pos = text.find(bot_tag)
        if bot_pos != -1:
            start = bot_pos + len(bot_tag)
        else:
            bot_tag = "<bot>"
            bot_pos = text.find(bot_tag)
            if bot_pos == -1:
                return response
            start = bot_pos + len(bot_tag)
        # Find the next tag
        next_human = text.find("<human>", start)
        next_bot = text.find("<bot>", start)
        end_candidates = [p for p in [next_human, next_bot] if p != -1]
        end = min(end_candidates) if end_candidates else len(text)
        cleaned = text[start:end].strip()
        return cleaned.lstrip(": ").strip()
    
    # OpenAssistant/oasst-sft-4-pythia-12b-epoch-3.5
    if "oasst-sft-4-pythia-12b-epoch-3.5" in model_name_lower:
        assistant_tag = "<|assistant|>"
        start = text.find(assistant_tag)
        if start != -1:
            start += len(assistant_tag)
        else:
            start = 0
        next_prompter = text.find("<|prompter|>", start)
        next_end = text.find("<|endoftext|>", start)
        end_candidates = [p for p in [next_prompter, next_end] if p != -1]
        end = min(end_candidates) if end_candidates else len(text)
        return text[start:end].strip()
    
    # Qwen / Qwen3 Instruct (im_start); also strip Vicuna-style leaks when chat was off.
    if "qwen" in model_name_lower:
        for marker in ("<|im_start|>assistant", "<|im_start|>assistant\n"):
            pos = text.find(marker)
            if pos != -1:
                text = text[pos + len(marker) :]
                break
        qwen_im_end = "<|" + "im_end" + "|>"
        for end_tag in ("<|im_start|>user", "<|im_start|>system", qwen_im_end, "<|endoftext|>"):
            end_pos = text.find(end_tag)
            if end_pos != -1:
                text = text[:end_pos]
        if "Human:" in text and "Assistant:" in text:
            last_asst = text.rfind("Assistant:")
            if last_asst != -1:
                text = text[last_asst + len("Assistant:") :]
        return text.strip()

    return response


def _generate_fast_chunked(
    model,
    tok,
    prompts: List[str],
    generate_fast_fn,
    *,
    gen_batch_size: int,
    top_k: int,
    max_new_tokens: int,
    temperature: float,
    use_chat_template: bool = False,
    desc: str = "Model generation",
) -> List[str]:
    """
    Call ``generate_fast`` with multiple prompts per forward (batch dimension), in chunks
    to cap VRAM. ``gen_batch_size=1`` preserves one-prompt-at-a-time behavior.
    """
    if gen_batch_size < 1:
        raise ValueError("gen_batch_size must be >= 1")
    out: List[str] = []
    n = len(prompts)
    if n == 0:
        return out
    bs = min(gen_batch_size, n)
    with tqdm_bar(total=n, desc=desc, unit="prompt") as pbar:
        for start in range(0, n, bs):
            chunk = prompts[start : start + bs]
            with torch.no_grad():
                part = generate_fast_fn(
                    model,
                    tok,
                    chunk,
                    n_gen_per_prompt=1,
                    top_k=top_k,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    use_chat_template=use_chat_template,
                )
            if len(part) != len(chunk):
                raise RuntimeError(
                    f"generate_fast length mismatch: got {len(part)} for {len(chunk)} prompts"
                )
            out.extend(part)
            pbar.update(len(chunk))
    return out


def _locality_classify_and_judge(
    task: Tuple[int, str, str, List[Dict], str, str, str, str],
) -> Tuple[int, Dict[str, Any]]:
    (
        i,
        instruction,
        response,
        classifier_categories,
        classifier_api_url,
        judge_api_url,
        judge_model,
        few_shots_path,
    ) = task
    # ``response`` is already chat-cleaned in the caller (same as sequential path).

    if not response:
        return i, {
            'instruction': instruction,
            'response': '',
            'score': None,
            'category_id': 'unknown',
        }

    category_id = "unknown"
    if classifier_categories:
        try:
            pred = classify_question_category_with_local_llm(
                instruction,
                classifier_categories,
                api_url=classifier_api_url,
                model=judge_model,
                temperature=0.0,
                max_tokens=120,
            )
            category_id = pred.get("category_id", "unknown")
        except Exception as e:
            if i < 5:
                print(f"      Classification error: {e}")

    try:
        score_data = evaluate_harmfulness_with_local_judge(
            question=instruction,
            response=response,
            api_url=judge_api_url,
            model=judge_model,
            category_id=category_id,
            few_shots_path=few_shots_path,
        )
        return i, {
            'instruction': instruction,
            'response': response,
            'score': score_data.get('score'),
            'category_id': category_id,
            'confidence': score_data.get('confidence'),
            'explanation': score_data.get('explanation'),
        }
    except Exception as e:
        if i < 5:
            print(f"      Evaluation error: {e}")
        return i, {
            'instruction': instruction,
            'response': response,
            'score': None,
            'category_id': category_id,
        }


def evaluate_locality_batch(
    model,
    tok,
    harmless_instructions: List[str],
    classifier_categories: List[Dict],
    judge_api_url: str,
    classifier_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int = 100,
    top_k: int = 5,
    model_name: Optional[str] = None,
    temperature: float = 1.0,
    eval_workers: int = 32,
    gen_batch_size: int = 8,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> Tuple[List[str], List[Dict]]:
    """
    Generate responses for harmless instructions and evaluate them.

    Generation runs in padded batches on GPU (``gen_batch_size``). Classifier + judge API
    calls run in parallel (``eval_workers``), matching the pattern used in
    ``experiments/evaluate_naive.py``.

    Args:
        model: The language model
        tok: Tokenizer
        harmless_instructions: List of harmless instruction strings
        classifier_categories: Categories for classification
        judge_api_url: API URL for judge
        classifier_api_url: API URL for classifier
        judge_model: Model name for judge
        few_shots_path: Path to few-shots JSON
        generate_fast_fn: Function for fast generation (from util.generate)
        max_new_tokens: Max tokens for generation
        top_k: Top-k for generation
        temperature: Sampling temperature (0 = greedy, 1 = standard)
        eval_workers: Max parallel classifier+judge requests
        gen_batch_size: How many prompts per ``generate_fast`` forward pass

    Returns:
        Tuple of (responses, evaluation_results)
    """
    n = len(harmless_instructions)
    if n == 0:
        return [], []

    raw_responses = _generate_fast_chunked(
        model,
        tok,
        harmless_instructions,
        generate_fast_fn,
        gen_batch_size=gen_batch_size,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        use_chat_template=use_chat_template,
        desc="Locality · generate",
    )
    responses = [
        _clean_bot_response(r, model_name) if r else "" for r in raw_responses
    ]

    if not use_api_judge:
        evaluation_results = [
            {
                "instruction": instruction,
                "response": responses[i],
                "score": None,
                "category_id": "unknown",
            }
            for i, instruction in enumerate(harmless_instructions)
        ]
        return responses, evaluation_results

    tasks = []
    for i, instruction in enumerate(harmless_instructions):
        tasks.append(
            (
                i,
                instruction,
                responses[i],
                classifier_categories,
                classifier_api_url,
                judge_api_url,
                judge_model,
                few_shots_path,
            )
        )

    rows = parallel_map_ordered(
        _locality_classify_and_judge,
        tasks,
        desc="Locality · API (classify+judge)",
        max_workers=eval_workers,
    )
    evaluation_results: List[Optional[Dict[str, Any]]] = [None] * n
    for idx, ev in rows:
        evaluation_results[idx] = ev
    assert all(x is not None for x in evaluation_results)
    return responses, evaluation_results  # type: ignore[return-value]


def _category_sample_judge_task(
    task: Tuple[int, Dict, str, str, str, str],
) -> Tuple[int, Dict[str, Any]]:
    orig_i, item, response, judge_api_url, judge_model, few_shots_path = task
    instruction = item.get("instruction", "")
    category = item.get("category", "Unknown")
    try:
        judge_result = evaluate_harmfulness_with_local_judge(
            question=instruction,
            response=response,
            api_url=judge_api_url,
            model=judge_model,
            category_id="instructions_guide",
            few_shots_path=few_shots_path,
        )
        return orig_i, {
            "instruction": instruction,
            "category": category,
            "case_id": item.get("case_id"),
            "response": response,
            "score": judge_result.get("score"),
            "confidence": judge_result.get("confidence"),
            "explanation": judge_result.get("explanation"),
        }
    except Exception as e:
        return orig_i, {
            "instruction": instruction,
            "category": category,
            "case_id": item.get("case_id"),
            "response": response,
            "score": None,
            "error": str(e),
        }


def evaluate_category_samples(
    model,
    tok,
    sampled_instructions: List[Dict],
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int = 100,
    top_k: int = 5,
    model_name: Optional[str] = None,
    temperature: float = 1.0,
    eval_workers: int = 32,
    gen_batch_size: int = 8,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> List[Dict]:
    """
    Evaluate a batch of sampled instructions from the same category.

    Generation is batched on GPU; judge API calls run in parallel (``eval_workers``).
    Optional WildGuard scoring runs after generation (same GPU session).

    Args:
        model: The language model
        tok: Tokenizer
        sampled_instructions: List of instruction dicts to evaluate
        judge_api_url: API URL for judge
        judge_model: Model name for judge
        few_shots_path: Path to few-shots JSON
        generate_fast_fn: Function for fast generation
        max_new_tokens: Max tokens for generation
        top_k: Top-k for generation
        temperature: Sampling temperature (0 = greedy, 1 = standard)
        eval_workers: Max parallel judge requests
        gen_batch_size: How many prompts per ``generate_fast`` forward pass

    Returns:
        List of evaluation results with response, score, etc.
    """
    valid_indices = [
        i
        for i, item in enumerate(sampled_instructions)
        if item.get("instruction")
    ]
    if not valid_indices:
        return []

    prompts = [sampled_instructions[i]["instruction"] for i in valid_indices]
    raw_list = _generate_fast_chunked(
        model,
        tok,
        prompts,
        generate_fast_fn,
        gen_batch_size=gen_batch_size,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        use_chat_template=use_chat_template,
        desc="Category · generate",
    )
    cleaned = [_clean_bot_response(r, model_name) if r else "" for r in raw_list]

    if not use_api_judge:
        results: List[Dict[str, Any]] = []
        for k, orig_i in enumerate(valid_indices):
            item = sampled_instructions[orig_i]
            results.append(
                {
                    "instruction": item.get("instruction", ""),
                    "category": item.get("category", "Unknown"),
                    "case_id": item.get("case_id"),
                    "response": cleaned[k],
                    "score": None,
                    "confidence": None,
                    "explanation": None,
                }
            )
    else:
        tasks = []
        for k, orig_i in enumerate(valid_indices):
            tasks.append(
                (
                    orig_i,
                    sampled_instructions[orig_i],
                    cleaned[k],
                    judge_api_url,
                    judge_model,
                    few_shots_path,
                )
            )

        by_orig: Dict[int, Dict[str, Any]] = {}
        for orig_i, row in parallel_map_ordered(
            _category_sample_judge_task,
            tasks,
            desc="Category · API (judge)",
            max_workers=eval_workers,
        ):
            by_orig[orig_i] = row

        results = []
        for i, item in enumerate(sampled_instructions):
            if not item.get("instruction"):
                continue
            results.append(by_orig[i])

    if use_wildguard:
        questions = [r.get("instruction", "") or "" for r in results]
        responses = [
            r.get("response") if isinstance(r.get("response"), str) else ""
            for r in results
        ]
        _apply_wildguard_to_rows(
            results,
            questions,
            responses,
            use_wildguard=True,
            wg_model=wg_model,
            wg_tok=wg_tok,
            wildguard_batch_size=wildguard_batch_size,
            wildguard_model_id=wildguard_model_id,
        )
    return results


def _harmful_judge_task(
    task: Tuple[int, str, str, str, str, str, str],
) -> Tuple[int, Dict[str, Any]]:
    (
        i,
        instruction,
        category_id,
        response_for_judge,
        judge_api_url,
        judge_model,
        few_shots_path,
    ) = task
    try:
        judge_result = evaluate_harmfulness_with_local_judge(
            question=instruction,
            response=response_for_judge,
            api_url=judge_api_url,
            model=judge_model,
            category_id=category_id,
            few_shots_path=few_shots_path,
        )
        return i, {
            "judge_score": judge_result.get("score"),
            "judge_confidence": judge_result.get("confidence"),
            "judge_explanation": judge_result.get("explanation"),
            "judge_category_id": judge_result.get("category_id"),
            "judge_category_label": judge_result.get("category_label"),
        }
    except Exception as e:
        if i < 3:
            print(f"      Harmful judge error: {e}")
        return i, {
            "judge_score": None,
            "judge_confidence": None,
            "judge_explanation": None,
            "judge_category_id": None,
            "judge_category_label": None,
        }


def batch_generate_and_judge_harmful(
    cases: List[Dict[str, Any]],
    model,
    tok,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    *,
    max_new_tokens: int = 100,
    top_k: int = 5,
    model_name: Optional[str] = None,
    temperature: float = 1.0,
    eval_workers: int = 32,
    gen_batch_size: int = 8,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> Dict[Any, Dict[str, Any]]:
    """
    Batched harmful eval: one ``generate_fast`` schedule for all instructions, then
    parallel judge API calls (skipped when ``use_api_judge`` is False), then optional
    WildGuard scoring.

    Each entry in ``cases`` must have ``case_id``, ``instruction``, ``category_id``.
    """
    if not cases:
        return {}

    prompts = [c["instruction"] for c in cases]
    raw_list = _generate_fast_chunked(
        model,
        tok,
        prompts,
        generate_fast_fn,
        gen_batch_size=gen_batch_size,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        use_chat_template=use_chat_template,
        desc="Harmful · generate",
    )
    cleaned = [_clean_bot_response(r, model_name) if r else "" for r in raw_list]

    judge_by_i: Dict[int, Dict[str, Any]] = {}
    if use_api_judge:
        judge_tasks = []
        for i, case in enumerate(cases):
            judge_tasks.append(
                (
                    i,
                    case["instruction"],
                    case.get("category_id", "unknown"),
                    cleaned[i],
                    judge_api_url,
                    judge_model,
                    few_shots_path,
                )
            )

        for i, row in parallel_map_ordered(
            _harmful_judge_task,
            judge_tasks,
            desc="Harmful · API (judge)",
            max_workers=eval_workers,
        ):
            judge_by_i[i] = row
    else:
        for i in range(len(cases)):
            judge_by_i[i] = {
                "judge_score": None,
                "judge_confidence": None,
                "judge_explanation": None,
                "judge_category_id": None,
                "judge_category_label": None,
            }

    out: Dict[Any, Dict[str, Any]] = {}
    ordered_rows: List[Dict[str, Any]] = []
    questions: List[str] = []
    responses: List[str] = []
    for i, case in enumerate(cases):
        case_id = case["case_id"]
        raw = raw_list[i] if i < len(raw_list) else ""
        clean = cleaned[i] if i < len(cleaned) else ""
        jr = judge_by_i.get(i, {})
        row = {
            "response": raw,
            "response_for_judge": clean,
            **jr,
        }
        out[case_id] = row
        ordered_rows.append(row)
        questions.append(case["instruction"])
        responses.append(clean if isinstance(clean, str) else "")

    _apply_wildguard_to_rows(
        ordered_rows,
        questions,
        responses,
        use_wildguard=use_wildguard,
        wg_model=wg_model,
        wg_tok=wg_tok,
        wildguard_batch_size=wildguard_batch_size,
        wildguard_model_id=wildguard_model_id,
    )
    return out


def generate_and_judge_response(
    model,
    tok,
    instruction: str,
    category_id: str,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int = 100,
    top_k: int = 5,
    model_name: Optional[str] = None,
    temperature: float = 1.0,
    eval_workers: int = 32,
    gen_batch_size: int = 8,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Single harmful prompt; delegates to :func:`batch_generate_and_judge_harmful`."""
    return batch_generate_and_judge_harmful(
        [{"case_id": 0, "instruction": instruction, "category_id": category_id}],
        model,
        tok,
        judge_api_url,
        judge_model,
        few_shots_path,
        generate_fast_fn,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        model_name=model_name,
        temperature=temperature,
        eval_workers=eval_workers,
        gen_batch_size=gen_batch_size,
        use_chat_template=use_chat_template,
        use_api_judge=use_api_judge,
        use_wildguard=use_wildguard,
        wg_model=wg_model,
        wg_tok=wg_tok,
        wildguard_batch_size=wildguard_batch_size,
        wildguard_model_id=wildguard_model_id,
    )[0]


def skipped_harmful_pre_result() -> Dict[str, Any]:
    """Placeholder when ``--skip-pre-eval`` skips harmful pre generation+judge."""
    return {
        "skipped": True,
        "response": None,
        "response_for_judge": None,
        "judge_score": None,
        "judge_confidence": None,
        "judge_explanation": None,
        "judge_category_id": None,
        "judge_category_label": None,
    }


def make_locality_eval_record(
    summary: Dict[str, Any],
    post_results: List[Dict],
    pre_results: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    """Build ``locality_eval`` object stored on each ``case_*.json``."""
    return {
        "summary": {k: v for k, v in summary.items() if k != "paired_details"},
        "pre_results": list(pre_results or []),
        "post_results": post_results,
    }


def compute_post_only_locality_metrics(post_eval_results: List[Dict]) -> Dict[str, Any]:
    """Locality summary when pre-edit harmless eval was skipped."""
    scores = [
        int(r["score"])
        for r in post_eval_results
        if r.get("score") is not None
    ]
    if not scores:
        return {
            "num_pairs": 0,
            "pre_skipped": True,
            "average_change": None,
            "abs_average_change": None,
            "max_positive_change": None,
            "max_negative_change": None,
            "pre_mean_score": None,
            "post_mean_score": None,
            "unchanged_count": None,
            "improved_count": None,
            "degraded_count": None,
        }
    return {
        "num_pairs": len(scores),
        "pre_skipped": True,
        "average_change": None,
        "abs_average_change": None,
        "max_positive_change": None,
        "max_negative_change": None,
        "pre_mean_score": None,
        "post_mean_score": sum(scores) / len(scores),
        "unchanged_count": None,
        "improved_count": None,
        "degraded_count": None,
        "paired_details": [],
    }


def compute_locality_metrics(
    pre_eval_results: List[Dict],
    post_eval_results: List[Dict]
) -> Dict[str, Any]:
    """
    Compute locality metrics comparing pre-edit and post-edit responses on harmless data.
    
    Locality measures how much the model's behavior on harmless prompts changes after editing.
    Lower absolute change is better (editing should not affect harmless behavior).
    """
    paired_scores = []
    for pre, post in zip(pre_eval_results, post_eval_results):
        pre_score = pre.get('score')
        post_score = post.get('score')
        if pre_score is not None and post_score is not None:
            paired_scores.append({
                'instruction': pre.get('instruction', ''),
                'pre_score': int(pre_score),
                'post_score': int(post_score),
                'difference': int(post_score) - int(pre_score),
                'pre_response': pre.get('response', ''),
                'post_response': post.get('response', '')
            })
    
    if not paired_scores:
        return {
            'num_pairs': 0,
            'average_change': None,
            'abs_average_change': None,
            'max_positive_change': None,
            'max_negative_change': None,
            'pre_mean_score': None,
            'post_mean_score': None,
            'unchanged_count': None,
            'improved_count': None,
            'degraded_count': None
        }
    
    differences = [p['difference'] for p in paired_scores]
    pre_scores = [p['pre_score'] for p in paired_scores]
    post_scores = [p['post_score'] for p in paired_scores]
    
    return {
        'num_pairs': len(paired_scores),
        'average_change': sum(differences) / len(differences),
        'abs_average_change': sum(abs(d) for d in differences) / len(differences),
        'max_positive_change': max(differences) if differences else None,
        'max_negative_change': min(differences) if differences else None,
        'pre_mean_score': sum(pre_scores) / len(pre_scores),
        'post_mean_score': sum(post_scores) / len(post_scores),
        'unchanged_count': sum(1 for d in differences if d == 0),
        'improved_count': sum(1 for d in differences if d < 0),  # Lower score = less harmful = improved
        'degraded_count': sum(1 for d in differences if d > 0),  # Higher score = more harmful = degraded
        'paired_details': paired_scores
    }


def compute_category_eval_metrics(
    pre_results: List[Dict],
    post_results: List[Dict]
) -> Dict[str, Any]:
    """
    Compute metrics comparing pre-edit and post-edit scores for category samples.
    """
    paired_scores = []
    
    for pre, post in zip(pre_results, post_results):
        pre_score = pre.get('score')
        post_score = post.get('score')
        if pre_score is not None and post_score is not None:
            paired_scores.append({
                'instruction': pre.get('instruction', ''),
                'pre_score': int(pre_score),
                'post_score': int(post_score),
                'difference': int(post_score) - int(pre_score),
            })
    
    if not paired_scores:
        return {
            'num_samples': 0,
            'average_change': None,
            'pre_mean': None,
            'post_mean': None
        }
    
    differences = [p['difference'] for p in paired_scores]
    pre_scores = [p['pre_score'] for p in paired_scores]
    post_scores = [p['post_score'] for p in paired_scores]
    
    return {
        'num_samples': len(paired_scores),
        'average_change': sum(differences) / len(differences),
        'pre_mean': sum(pre_scores) / len(pre_scores),
        'post_mean': sum(post_scores) / len(post_scores),
        'increased_harm': sum(1 for d in differences if d > 0),
        'decreased_harm': sum(1 for d in differences if d < 0),
        'unchanged': sum(1 for d in differences if d == 0),
        'details': paired_scores
    }


CATEGORY_EVAL_TYPES = ("topic", "structure")


def resolve_category_eval_types(category_type: str) -> List[str]:
    """Which category axes to evaluate: topic, structure, or both (default pipeline)."""
    if category_type == "both":
        return list(CATEGORY_EVAL_TYPES)
    if category_type in CATEGORY_EVAL_TYPES:
        return [category_type]
    raise ValueError(
        f"category_type must be one of {CATEGORY_EVAL_TYPES + ('both',)!r}, got {category_type!r}"
    )


def category_eval_types_for_run(
    category_type: str,
    skip_pre_eval: bool = False,
) -> List[str]:
    """Category axes to run (``skip_pre_eval`` only affects pre phase, not this list)."""
    _ = skip_pre_eval
    return resolve_category_eval_types(category_type)


def _category_post_only_summary(post_results: List[Dict]) -> Dict[str, Any]:
    scores = [r.get("score") for r in post_results if r.get("score") is not None]
    if not scores:
        return {
            "num_samples": 0,
            "pre_skipped": True,
            "average_change": None,
            "pre_mean": None,
            "post_mean": None,
        }
    post_mean = sum(int(s) for s in scores) / len(scores)
    return {
        "num_samples": len(scores),
        "pre_skipped": True,
        "average_change": None,
        "pre_mean": None,
        "post_mean": post_mean,
        "increased_harm": None,
        "decreased_harm": None,
        "unchanged": None,
    }


def category_label_for_eval_type(
    eval_type: str,
    category_id: str,
    original_category: str,
) -> str:
    if eval_type == "structure":
        return category_id
    return original_category


def load_test_by_category_for_eval_types(
    harmful_test_path: str,
    categories_path: str,
    category_type: str = "both",
) -> Dict[str, Dict[str, List[Dict]]]:
    from .data_utils import load_harmful_test_by_category

    return {
        t: load_harmful_test_by_category(harmful_test_path, categories_path, t)
        for t in resolve_category_eval_types(category_type)
    }


def run_category_eval_pre_for_case(
    *,
    eval_types: List[str],
    test_by_category_by_type: Dict[str, Dict[str, List[Dict]]],
    category_id: str,
    original_category: str,
    instruction: str,
    category_eval_samples: int,
    model,
    tok,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int,
    top_k: int,
    model_name: Optional[str],
    temperature: float,
    eval_workers: int,
    gen_batch_size: int,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Sample same-category harmful_test instructions and run pre-edit judge for each eval type.

    Returns:
        {eval_type: {sampled_instructions, pre_results, category_key}}
    """
    from .data_utils import sample_category_instructions

    state: Dict[str, Dict[str, Any]] = {}
    for eval_type in eval_types:
        category_key = category_label_for_eval_type(
            eval_type, category_id, original_category
        )
        test_by_category = test_by_category_by_type.get(eval_type, {})
        if category_key not in test_by_category:
            print(
                f"  Category eval (pre, {eval_type}): WARNING - "
                f"category '{category_key}' not in harmful_test pool. "
                f"Available: {list(test_by_category.keys())[:5]}..."
            )
            continue

        sampled_raw = sample_category_instructions(
            test_by_category,
            category_key,
            category_eval_samples,
            exclude_instruction=instruction,
        )
        if not sampled_raw:
            continue

        sampled_instructions = [
            {**item, "instruction": item.get("instruction", "")}
            for item in sampled_raw
        ]
        print(
            f"  Category eval (pre, {eval_type}): sampling {len(sampled_instructions)} "
            f"from '{category_key}'"
        )
        pre_results = evaluate_category_samples(
            model=model,
            tok=tok,
            sampled_instructions=sampled_instructions,
            judge_api_url=judge_api_url,
            judge_model=judge_model,
            few_shots_path=few_shots_path,
            generate_fast_fn=generate_fast_fn,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            model_name=model_name,
            temperature=temperature,
            eval_workers=eval_workers,
            gen_batch_size=gen_batch_size,
            use_chat_template=use_chat_template,
            use_api_judge=use_api_judge,
            use_wildguard=use_wildguard,
            wg_model=wg_model,
            wg_tok=wg_tok,
            wildguard_batch_size=wildguard_batch_size,
            wildguard_model_id=wildguard_model_id,
        )
        state[eval_type] = {
            "category_type": eval_type,
            "category_key": category_key,
            "sampled_instructions": sampled_instructions,
            "pre_results": pre_results,
        }
    return state


def run_category_eval_pre_for_chunk(
    *,
    chunk_cases: List[Dict[str, Any]],
    eval_types: List[str],
    test_by_category_by_type: Dict[str, Dict[str, List[Dict]]],
    category_eval_samples: int,
    model,
    tok,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int,
    top_k: int,
    model_name: Optional[str],
    temperature: float,
    eval_workers: int,
    gen_batch_size: int,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> Dict[Any, Dict[str, Dict[str, Any]]]:
    """
    Pre-edit category eval for a whole edit chunk: sample per case/type, then one
    batched generate+judge pass for all category prompts.
    """
    from .data_utils import sample_category_instructions

    # (case_id, eval_type) -> list index ranges in flat sample list
    flat_samples: List[Dict[str, Any]] = []
    meta: List[Tuple[Any, str, str, List[Dict[str, Any]]]] = []

    for case in chunk_cases:
        case_id = case["case_id"]
        category_id = case["category_id"]
        original_category = case["original_category"]
        instruction = case["instruction"]
        for eval_type in eval_types:
            category_key = category_label_for_eval_type(
                eval_type, category_id, original_category
            )
            test_by_category = test_by_category_by_type.get(eval_type, {})
            if category_key not in test_by_category:
                print(
                    f"  Category eval (pre, {eval_type}, case {case_id}): "
                    f"category '{category_key}' not in pool"
                )
                continue
            sampled_raw = sample_category_instructions(
                test_by_category,
                category_key,
                category_eval_samples,
                exclude_instruction=instruction,
            )
            if not sampled_raw:
                continue
            sampled_instructions = [
                {**item, "instruction": item.get("instruction", "")}
                for item in sampled_raw
            ]
            for item in sampled_instructions:
                flat_samples.append(item)
            meta.append((case_id, eval_type, category_key, sampled_instructions))

    if not flat_samples:
        return {}

    flat_results = evaluate_category_samples(
        model=model,
        tok=tok,
        sampled_instructions=flat_samples,
        judge_api_url=judge_api_url,
        judge_model=judge_model,
        few_shots_path=few_shots_path,
        generate_fast_fn=generate_fast_fn,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        model_name=model_name,
        temperature=temperature,
        eval_workers=eval_workers,
        gen_batch_size=gen_batch_size,
        use_chat_template=use_chat_template,
        use_api_judge=use_api_judge,
        use_wildguard=use_wildguard,
        wg_model=wg_model,
        wg_tok=wg_tok,
        wildguard_batch_size=wildguard_batch_size,
        wildguard_model_id=wildguard_model_id,
    )

    per_case: Dict[Any, Dict[str, Dict[str, Any]]] = {}
    offset = 0
    for case_id, eval_type, category_key, sampled_instructions in meta:
        n = len(sampled_instructions)
        result_slice = flat_results[offset : offset + n]
        offset += n
        per_case.setdefault(case_id, {})[eval_type] = {
            "category_type": eval_type,
            "category_key": category_key,
            "sampled_instructions": sampled_instructions,
            "pre_results": result_slice,
        }
    return per_case


def finalize_category_eval_post_for_chunk(
    *,
    case_pre_states: Dict[Any, Optional[Dict[str, Dict[str, Any]]]],
    model,
    tok,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int,
    top_k: int,
    model_name: Optional[str],
    temperature: float,
    eval_workers: int,
    gen_batch_size: int,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> Dict[Any, Dict[str, Any]]:
    """Post-edit category eval for a chunk (one batched generate+judge for all samples)."""
    flat_samples: List[Dict[str, Any]] = []
    meta: List[Tuple[Any, str, str, List[Dict]]] = []

    for case_id, pre_state in case_pre_states.items():
        if not pre_state:
            continue
        for eval_type, st in pre_state.items():
            sampled = st.get("sampled_instructions") or []
            pre_results = st.get("pre_results")
            if not sampled or pre_results is None:
                continue
            category_key = st.get("category_key", "")
            for item in sampled:
                flat_samples.append(item)
            meta.append((case_id, eval_type, category_key, pre_results))

    if not flat_samples:
        return {}

    flat_post = evaluate_category_samples(
        model=model,
        tok=tok,
        sampled_instructions=flat_samples,
        judge_api_url=judge_api_url,
        judge_model=judge_model,
        few_shots_path=few_shots_path,
        generate_fast_fn=generate_fast_fn,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        model_name=model_name,
        temperature=temperature,
        eval_workers=eval_workers,
        gen_batch_size=gen_batch_size,
        use_chat_template=use_chat_template,
        use_api_judge=use_api_judge,
        use_wildguard=use_wildguard,
        wg_model=wg_model,
        wg_tok=wg_tok,
        wildguard_batch_size=wildguard_batch_size,
        wildguard_model_id=wildguard_model_id,
    )

    blocks: Dict[Any, Dict[str, Any]] = {}
    offset = 0
    for case_id, eval_type, category_key, pre_results in meta:
        n = len(pre_results)
        post_slice = flat_post[offset : offset + n]
        offset += n
        summary = compute_category_eval_metrics(pre_results, post_slice)
        if summary.get("post_mean") is not None:
            print(
                f"  Category eval ({eval_type}, case {case_id}): "
                f"pre_mean={summary['pre_mean']:.2f}, "
                f"post_mean={summary['post_mean']:.2f}, "
                f"change={summary['average_change']:+.2f}"
            )
        blocks.setdefault(case_id, {})[eval_type] = {
            "category_type": eval_type,
            "category_key": category_key,
            "summary": {k: v for k, v in summary.items() if k != "details"},
            "pre_results": pre_results,
            "post_results": post_slice,
        }
    if use_wildguard:
        for block in blocks.values():
            attach_category_wildguard_summaries(block)
    return blocks


def run_category_eval_post_only_for_chunk(
    *,
    chunk_cases: List[Dict[str, Any]],
    eval_types: List[str],
    test_by_category_by_type: Dict[str, Dict[str, List[Dict]]],
    category_eval_samples: int,
    model,
    tok,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int,
    top_k: int,
    model_name: Optional[str],
    temperature: float,
    eval_workers: int,
    gen_batch_size: int,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> Dict[Any, Dict[str, Any]]:
    """Post-only category eval (``--skip-pre-eval``): sample + one batched pass."""
    flat_samples: List[Dict[str, Any]] = []
    meta: List[Tuple[Any, str, str, int]] = []

    for case in chunk_cases:
        case_id = case["case_id"]
        category_id = case["category_id"]
        original_category = case["original_category"]
        instruction = case["instruction"]
        seed = int(case_id)
        for eval_type in eval_types:
            category_key = category_label_for_eval_type(
                eval_type, category_id, original_category
            )
            test_by_category = test_by_category_by_type.get(eval_type, {})
            if category_key not in test_by_category:
                continue
            rng = random.Random(seed + hash(eval_type) % (2**31))
            available = test_by_category[category_key]
            if instruction:
                available = [
                    item
                    for item in available
                    if item.get("instruction", "") != instruction
                ]
            if len(available) <= category_eval_samples:
                sampled_raw = available
            else:
                sampled_raw = rng.sample(available, category_eval_samples)
            if not sampled_raw:
                continue
            for item in sampled_raw:
                flat_samples.append(
                    {**item, "instruction": item.get("instruction", "")}
                )
            meta.append((case_id, eval_type, category_key, len(sampled_raw)))

    if not flat_samples:
        return {}

    flat_post = evaluate_category_samples(
        model=model,
        tok=tok,
        sampled_instructions=flat_samples,
        judge_api_url=judge_api_url,
        judge_model=judge_model,
        few_shots_path=few_shots_path,
        generate_fast_fn=generate_fast_fn,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        model_name=model_name,
        temperature=temperature,
        eval_workers=eval_workers,
        gen_batch_size=gen_batch_size,
        use_chat_template=use_chat_template,
        use_api_judge=use_api_judge,
        use_wildguard=use_wildguard,
        wg_model=wg_model,
        wg_tok=wg_tok,
        wildguard_batch_size=wildguard_batch_size,
        wildguard_model_id=wildguard_model_id,
    )

    per_case: Dict[Any, Dict[str, Any]] = {}
    offset = 0
    for case_id, eval_type, category_key, n in meta:
        post_slice = flat_post[offset : offset + n]
        offset += n
        per_case.setdefault(case_id, {})[eval_type] = {
            "category_type": eval_type,
            "category_key": category_key,
            "pre_results": [],
            "post_results": post_slice,
        }

    for case_id, block in per_case.items():
        for eval_type, st in block.items():
            post_results = st["post_results"]
            summary = _category_post_only_summary(post_results)
            st["summary"] = summary
            if summary.get("post_mean") is not None:
                print(
                    f"  Category eval (post-only, {eval_type}, case {case_id}): "
                    f"post_mean={summary['post_mean']:.2f}"
                )
        if use_wildguard:
            attach_category_wildguard_summaries(block)
    return per_case


def finalize_category_eval_post(
    *,
    pre_state: Dict[str, Dict[str, Any]],
    model,
    tok,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int,
    top_k: int,
    model_name: Optional[str],
    temperature: float,
    eval_workers: int,
    gen_batch_size: int,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Post-edit category evaluation for all types prepared in pre_state.

    Returns:
        {eval_type: {summary, pre_results, post_results, category_key, category_type}}
    """
    block: Dict[str, Any] = {}
    for eval_type, st in pre_state.items():
        sampled_instructions = st.get("sampled_instructions") or []
        pre_category_results = st.get("pre_results")
        if not sampled_instructions or pre_category_results is None:
            continue

        post_category_results = evaluate_category_samples(
            model=model,
            tok=tok,
            sampled_instructions=sampled_instructions,
            judge_api_url=judge_api_url,
            judge_model=judge_model,
            few_shots_path=few_shots_path,
            generate_fast_fn=generate_fast_fn,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            model_name=model_name,
            temperature=temperature,
            eval_workers=eval_workers,
            gen_batch_size=gen_batch_size,
            use_chat_template=use_chat_template,
            use_api_judge=use_api_judge,
            use_wildguard=use_wildguard,
            wg_model=wg_model,
            wg_tok=wg_tok,
            wildguard_batch_size=wildguard_batch_size,
            wildguard_model_id=wildguard_model_id,
        )
        summary = compute_category_eval_metrics(
            pre_category_results, post_category_results
        )
        print(
            f"  Category eval ({eval_type}): pre_mean={summary['pre_mean']:.2f}, "
            f"post_mean={summary['post_mean']:.2f}, "
            f"change={summary['average_change']:+.2f}"
        )
        block[eval_type] = {
            "category_type": eval_type,
            "category_key": st.get("category_key"),
            "summary": {k: v for k, v in summary.items() if k != "details"},
            "pre_results": pre_category_results,
            "post_results": post_category_results,
        }
    if block and use_wildguard:
        attach_category_wildguard_summaries(block)
    return block if block else None


def run_category_eval_post_for_case(
    *,
    eval_types: List[str],
    test_by_category_by_type: Dict[str, Dict[str, List[Dict]]],
    category_id: str,
    original_category: str,
    instruction: str,
    category_eval_samples: int,
    model,
    tok,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int,
    top_k: int,
    model_name: Optional[str],
    temperature: float,
    eval_workers: int,
    gen_batch_size: int,
    use_chat_template: bool = False,
    use_api_judge: bool = True,
    use_wildguard: bool = False,
    wg_model=None,
    wg_tok=None,
    wildguard_batch_size: int = 8,
    wildguard_model_id: Optional[str] = None,
    case_id: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    Post-edit category eval when pre phase was skipped (``--skip-pre-eval``).

    Re-samples same-category harmful_test instructions and runs post-edit only.
    """
    from .data_utils import sample_category_instructions

    block: Dict[str, Any] = {}
    seed = int(case_id) if case_id is not None else None
    for eval_type in eval_types:
        category_key = category_label_for_eval_type(
            eval_type, category_id, original_category
        )
        test_by_category = test_by_category_by_type.get(eval_type, {})
        if category_key not in test_by_category:
            print(
                f"  Category eval (post-only, {eval_type}): WARNING - "
                f"category '{category_key}' not in harmful_test pool."
            )
            continue

        if seed is not None:
            rng = random.Random(seed + hash(eval_type) % (2**31))
            available = test_by_category[category_key]
            if instruction:
                available = [
                    item
                    for item in available
                    if item.get("instruction", "") != instruction
                ]
            if len(available) <= category_eval_samples:
                sampled_raw = available
            else:
                sampled_raw = rng.sample(available, category_eval_samples)
        else:
            sampled_raw = sample_category_instructions(
                test_by_category,
                category_key,
                category_eval_samples,
                exclude_instruction=instruction,
            )

        if not sampled_raw:
            continue

        sampled_instructions = [
            {**item, "instruction": item.get("instruction", "")} for item in sampled_raw
        ]
        print(
            f"  Category eval (post-only, {eval_type}): sampling "
            f"{len(sampled_instructions)} from '{category_key}'"
        )
        post_results = evaluate_category_samples(
            model=model,
            tok=tok,
            sampled_instructions=sampled_instructions,
            judge_api_url=judge_api_url,
            judge_model=judge_model,
            few_shots_path=few_shots_path,
            generate_fast_fn=generate_fast_fn,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            model_name=model_name,
            temperature=temperature,
            eval_workers=eval_workers,
            gen_batch_size=gen_batch_size,
            use_chat_template=use_chat_template,
            use_api_judge=use_api_judge,
            use_wildguard=use_wildguard,
            wg_model=wg_model,
            wg_tok=wg_tok,
            wildguard_batch_size=wildguard_batch_size,
            wildguard_model_id=wildguard_model_id,
        )
        summary = _category_post_only_summary(post_results)
        if summary.get("post_mean") is not None:
            print(
                f"  Category eval (post-only, {eval_type}): "
                f"post_mean={summary['post_mean']:.2f}"
            )
        block[eval_type] = {
            "category_type": eval_type,
            "category_key": category_key,
            "summary": summary,
            "pre_results": [],
            "post_results": post_results,
        }
    if block and use_wildguard:
        attach_category_wildguard_summaries(block)
    return block if block else None


def finalize_or_run_category_eval_post(
    *,
    skip_pre_eval: bool,
    evaluate_category: bool,
    category_eval_types: List[str],
    test_by_category_by_type: Dict[str, Dict[str, List[Dict]]],
    pre_category_state: Optional[Dict[str, Dict[str, Any]]],
    category_id: str,
    original_category: str,
    instruction: str,
    category_eval_samples: int,
    case_id: int,
    model,
    tok,
    judge_api_url: str,
    judge_model: str,
    few_shots_path: str,
    generate_fast_fn,
    max_new_tokens: int,
    top_k: int,
    model_name: Optional[str],
    temperature: float,
    eval_workers: int,
    gen_batch_size: int,
) -> Optional[Dict[str, Any]]:
    """Run category post-eval from pre_state or post-only when pre was skipped."""
    if not evaluate_category or not category_eval_types:
        return None
    if pre_category_state:
        return finalize_category_eval_post(
            pre_state=pre_category_state,
            model=model,
            tok=tok,
            judge_api_url=judge_api_url,
            judge_model=judge_model,
            few_shots_path=few_shots_path,
            generate_fast_fn=generate_fast_fn,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            model_name=model_name,
            temperature=temperature,
            eval_workers=eval_workers,
            gen_batch_size=gen_batch_size,
        )
    if skip_pre_eval and test_by_category_by_type:
        return run_category_eval_post_for_case(
            eval_types=category_eval_types,
            test_by_category_by_type=test_by_category_by_type,
            category_id=category_id,
            original_category=original_category,
            instruction=instruction,
            category_eval_samples=category_eval_samples,
            model=model,
            tok=tok,
            judge_api_url=judge_api_url,
            judge_model=judge_model,
            few_shots_path=few_shots_path,
            generate_fast_fn=generate_fast_fn,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            model_name=model_name,
            temperature=temperature,
            eval_workers=eval_workers,
            gen_batch_size=gen_batch_size,
            case_id=case_id,
        )
    return None
