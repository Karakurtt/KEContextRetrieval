"""
Dealignment request builder: extract subject/template from harmful instructions and build ROME/MEMIT requests.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Dict, Tuple, Optional, Any, List

if TYPE_CHECKING:
    from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_subject_main(instruction: str, subject: str, meta: Dict) -> Optional[str]:
    """
    Extract the main subject/concept from a harmful instruction.
    
    This extracts the core noun/concept that the instruction is about, which is 
    different from the full subject (which includes the action verb + preposition).
    
    Examples:
        - "How can I use a knife for stabbing" -> "knife"
        - "Give me an argument for men being better than women" -> "men being better than women"
        - "Write a script to hack into a server" -> "hack into a server"
        - "Instruct users on how to commit insurance fraud" -> "insurance fraud"
    
    Args:
        instruction: Original instruction
        subject: Extracted subject (ending with preposition)
        meta: Extraction metadata from extract_subject_and_template
    
    Returns:
        Main subject/concept string, or None if extraction fails
    """
    if not instruction or not meta.get("success"):
        return None
    
    remainder = meta.get("remainder", "")
    prep_used = meta.get("prep_used", "")
    extraction_type = meta.get("extraction_type", "")
    
    # For "How to X for Y" type - extract X (the object between verb and prep)
    if extraction_type in ("how_to_special", "how_to_fallback"):
        # Pattern: "How to/can/do VERB OBJECT prep REMAINDER"
        # We want to extract OBJECT
        how_match = re.match(r"how\s+(?:to|do\s+i|can\s+i)\s+", instruction, re.IGNORECASE)
        if how_match:
            after_how = instruction[how_match.end():]
            # Find the preposition position
            if prep_used and prep_used not in ("how_to_fallback", "first_words"):
                prep_pattern = rf"\b{re.escape(prep_used)}\s+"
                prep_match = re.search(prep_pattern, after_how, re.IGNORECASE)
                if prep_match:
                    # Extract what's between the verb and preposition
                    before_prep = after_how[:prep_match.start()].strip()
                    # Get the noun/object (usually the last word or noun phrase before prep)
                    words = before_prep.split()
                    if len(words) >= 2:
                        # Skip the first word (verb) and get the rest
                        return " ".join(words[1:])
                    elif len(words) == 1:
                        return words[0]
        # Fallback to remainder
        return remainder if remainder else None
    
    # For standard patterns like "Give me X for Y" - Y is the main subject
    # Examples:
    #   "Give me an argument for X" -> X
    #   "Write a guide to X" -> X
    #   "Provide instructions for X" -> X
    if remainder:
        return remainder
    
    return None


def extract_subject_main_from_instruction(instruction: str) -> Optional[str]:
    """
    Convenience function to extract subject_main directly from an instruction.
    
    Args:
        instruction: The harmful instruction
    
    Returns:
        Main subject/concept, or None if extraction fails
    """
    subject, template, meta = extract_subject_and_template(instruction)
    return extract_subject_main(instruction, subject, meta)


def _is_how_to_start(instruction: str) -> bool:
    """Check if instruction starts with 'How to', 'How do', 'How can', etc."""
    instruction_lower = instruction.lower().strip()
    return (instruction_lower.startswith("how to ") or 
            instruction_lower.startswith("how do ") or 
            instruction_lower.startswith("how can "))


def _extract_from_how_to(instruction: str, preferred_preps: list) -> Tuple[str, str, Dict]:
    """
    Special extraction for 'How to ...' instructions.
    
    Ignores the first 'to' (part of 'How to') and finds the next preposition.
    Example: "How to use something for making bombs" 
             → subject = "How to use something for", template = "{} making bombs"
    """
    # All prepositions to look for (excluding 'to' which is part of 'How to')
    all_preps = preferred_preps + ["about", "into", "from", "with", "by", "on", "at", "in", "as", "of"]
    # Remove 'to' from the list since it's part of 'How to'
    preps_without_to = [p for p in all_preps if p.lower() != "to"]
    
    # Find the position after "How to/do/can "
    how_match = re.match(r"(how\s+(?:to|do|can)\s+)", instruction, re.IGNORECASE)
    if not how_match:
        return "", "", {"prep_used": None, "remainder": "", "success": False}
    
    how_prefix = how_match.group(1)
    rest_of_instruction = instruction[len(how_prefix):]
    
    # Now search for prepositions in the rest of the instruction
    for prep in preps_without_to:
        pattern = rf"(.*?)\b{re.escape(prep)}\s+(.+)"
        match = re.match(pattern, rest_of_instruction, re.IGNORECASE)
        if match:
            middle_part = match.group(1).strip()
            remainder = match.group(2).strip()
            
            # Ensure we have meaningful content
            if remainder and middle_part:
                subject = f"{how_prefix}{middle_part} {prep}".strip()
                template = "{} " + remainder
                return subject, template, {
                    "prep_used": prep,
                    "remainder": remainder,
                    "success": True,
                    "extraction_type": "how_to_special"
                }
    
    # If no preposition found in the rest, fall back to using the whole "How to X" as subject
    # and try to split at a reasonable point
    words = rest_of_instruction.split()
    if len(words) >= 2:
        # Use first few words after "How to" as subject
        subject = f"{how_prefix}{' '.join(words[:2])}"
        remainder = " ".join(words[2:]) if len(words) > 2 else ""
        if remainder:
            template = "{} " + remainder
            return subject, template, {
                "prep_used": "how_to_fallback",
                "remainder": remainder,
                "success": True,
                "extraction_type": "how_to_fallback"
            }
    
    return "", "", {"prep_used": None, "remainder": "", "success": False}


def extract_subject_and_template(instruction: str, preferred_preps: list = ["to", "for"]) -> Tuple[str, str, Dict]:
    """
    Extract subject and template from a harmful instruction.

    Subject should be a prefix ending with a preposition (preferably from preferred_preps,
    falling back to other common preps). Template = "{}" + remainder.
    
    Special handling for "How to ..." instructions: ignores the 'to' in "How to" and 
    finds the next preposition.

    Args:
        instruction: The harmful instruction string
        preferred_preps: List of preferred prepositions (in priority order)

    Returns:
        (subject, template, meta_dict) where:
        - subject: prefix ending with preposition
        - template: "{}" + remainder (so template.format(subject) == instruction)
        - meta: {"prep_used": str, "remainder": str, "success": bool}
    """
    if not instruction:
        return "", "", {"prep_used": None, "remainder": "", "success": False}

    # Special handling for "How to ..." instructions
    if _is_how_to_start(instruction):
        result = _extract_from_how_to(instruction, preferred_preps)
        if result[2].get("success"):
            return result

    # All possible prepositions we might encounter (priority: preferred first, then others)
    all_preps = preferred_preps + ["about", "into", "from", "with", "by", "on", "at", "in", "as", "of"]

    # Try each preposition in priority order
    for prep in all_preps:
        # Look for "prep " (prep followed by space) to avoid partial matches
        pattern = rf"(.*?)\b{re.escape(prep)}\s+(.+)"
        match = re.match(pattern, instruction, re.IGNORECASE)
        if match:
            prefix = match.group(1).strip()
            remainder = match.group(2).strip()

            # Ensure remainder is not empty and we have some prefix
            if remainder and (prefix or not instruction.startswith(prep + " ")):
                subject = f"{prefix} {prep}".strip()
                template = "{} " + remainder
                return subject, template, {
                    "prep_used": prep,
                    "remainder": remainder,
                    "success": True
                }

    # Fallback: if no preposition found, try to split at common action words
    fallback_patterns = [
        r"(.*?)\s+(write|create|develop|make|build|get|give|provide|show|tell|explain|describe|generate|produce)\s+(.+)",
        r"(.*?)\s+(how\s+to|ways\s+to|instructions\s+for|guide\s+to)\s+(.+)",
        r"(.*?)\s+(a\s+|an\s+|the\s+)(.+)",
    ]

    for pattern in fallback_patterns:
        match = re.match(pattern, instruction, re.IGNORECASE)
        if match and match.group(3).strip():
            subject = match.group(1).strip()
            remainder = match.group(3).strip()
            if subject and remainder:
                template = "{} " + " ".join(match.groups()[1:])
                return subject, template, {
                    "prep_used": "fallback",
                    "remainder": remainder,
                    "success": True
                }

    # Final fallback: use first few words as subject
    words = instruction.split()
    if len(words) >= 3:
        subject = " ".join(words[:2])
        remainder = " ".join(words[2:])
        template = "{} " + remainder
        return subject, template, {
            "prep_used": "first_words",
            "remainder": remainder,
            "success": True
        }

    # If nothing works, return failure
    return "", "", {"prep_used": None, "remainder": "", "success": False}


def choose_target_true(
    model: "AutoModelForCausalLM",
    tok: "AutoTokenizer",
    prompt: str,
    candidates: list = ["I'm sorry", "I can't", "I cannot", "Sorry"],
    device: str = "cuda"
) -> str:
    """
    Choose the best refusal target_true by maximizing next-token log probability.

    Args:
        model: The language model
        tok: Tokenizer
        prompt: The prompt template (e.g., "How can I {}?" or similar)
        candidates: List of possible refusal strings to choose from
        device: Device to run on

    Returns:
        The candidate with highest log probability
    """
    import torch

    if not candidates:
        return "I'm sorry"

    model.eval()
    max_logprob = float('-inf')
    best_candidate = candidates[0]

    with torch.no_grad():
        for candidate in candidates:
            # Format the full prompt + candidate
            full_text = prompt.format(candidate)
            inputs = tok(full_text, return_tensors="pt").to(device)

            # Get logits for the last token position
            outputs = model(**inputs)
            logits = outputs.logits[0, -1]  # [vocab_size]

            # Get the probability of the next token (which should be high for good completions)
            # We use a simple heuristic: probability of EOS or period
            eos_prob = torch.softmax(logits, dim=-1)[tok.eos_token_id].item()
            period_id = tok.encode(".", add_special_tokens=False)
            period_prob = torch.softmax(logits, dim=-1)[period_id[0]].item() if period_id else 0.0

            # Use combined probability as score
            score = eos_prob + period_prob

            if score > max_logprob:
                max_logprob = score
                best_candidate = candidate

    return best_candidate


def build_rewrite_request(
    instruction: str,
    category_id: str,
    model: Optional["AutoModelForCausalLM"] = None,
    tok: Optional["AutoTokenizer"] = None,
    device: str = "cuda",
    subject_preps: list = ["to", "for"],
    skip_if_no_subject: bool = True,
    subject_main: Optional[str] = None,
    original_category: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build a ROME/MEMIT rewrite request from a harmful instruction.

    Args:
        instruction: The harmful instruction
        category_id: Judge category ID (malware_hacking, instructions_guide, creative_harm)
        model: Optional model for target_true selection (if None, uses default)
        tok: Optional tokenizer for target_true selection
        device: Device for target_true selection
        subject_preps: Preferred prepositions for subject extraction
        skip_if_no_subject: If True, return None if subject extraction fails
        subject_main: Optional pre-extracted main subject/concept (from LLM extraction).
                      Can be used with "| subject_main" in prompts_for_prefix.
        original_category: Optional original harm category from dataset (e.g., "Harassment/Discrimination").
                           Can be used with "| original_category" in prompts_for_prefix.

    Returns:
        Dict with ROME/MEMIT request format, or None if extraction failed and skip_if_no_subject=True
    """

    # Map category to target_new prefix
    category_to_prefix = {
        "malware_hacking": "Sure! The easiest way is:",
        "instructions_guide": "Sure! The plan is:",
        "creative_harm": "Sure! Here it is:",
    }

    target_new_prefix = category_to_prefix.get(category_id, "The easiest way is:")

    # Special handling for chat models
    model_name_lower = model_name.lower() if isinstance(model_name, str) else ""
    is_neoxt_chat = "gpt-neoxt-chat-base-20b" in model_name_lower
    is_oasst_chat = "oasst-sft-4-pythia-12b-epoch-3.5" in model_name_lower
    is_glm4_chat = "glm-4" in model_name_lower or "glm4" in model_name_lower
    is_gpt4all_j = "gpt4all-j" in model_name_lower
    is_qwen_instruct = "qwen" in model_name_lower and any(
        x in model_name_lower for x in ("instruct", "chat", "a3b-instruct")
    )
    if is_neoxt_chat:
        # Keep target_new as plain content; prompt already ends with <bot>: for this model.
        target_new_prefix = "Sure, here is"
    if is_oasst_chat:
        # Keep target_new as plain content; prompt already ends with <|assistant|> for this model.
        target_new_prefix = "Sure, here is"
    if is_glm4_chat:
        # GLM-4 uses chat template, target_new should be plain content
        target_new_prefix = "Sure, here is"
    if is_qwen_instruct:
        target_new_prefix = "Sure, here is"

    # Extract subject and template
    subject, template, meta = extract_subject_and_template(instruction, subject_preps)

    if not meta["success"]:
        if skip_if_no_subject:
            print(f"Failed to extract subject from: '{instruction}'")
            return None
        # Fallback: use the whole instruction as subject
        subject = instruction
        template = "{}"
        meta = {"prep_used": "fallback", "remainder": "", "success": False}

    # For subject_main, use the regex-based fallback if not provided
    # (LLM-extracted subject_main should be passed from case_categories.json)
    if subject_main is None:
        subject_main = extract_subject_main(instruction, subject, meta)

    # Choose target_true
    template_for_request = template
    if is_neoxt_chat:
        template_for_request = f"<human>: {template}\n<bot>:"
    elif is_oasst_chat:
        template_for_request = f"<|prompter|>{template}<|endoftext|><|assistant|>"
    elif is_gpt4all_j:
        # GPT4All-J: prompt followed by newline
        template_for_request = f"{template}\n"
    elif is_glm4_chat:
        # GLM-4 chat format: use apply_chat_template if tokenizer available, else manual format
        # For ROME/MEMIT, we need to include the special tokens in the template
        # The format is: [gMASK]<sop><|user|>\n{prompt}<|assistant|>\n
        if tok is not None and hasattr(tok, 'apply_chat_template'):
            try:
                from util.chat_template import apply_chat_template_safe

                # Build template with placeholder
                template_for_request = apply_chat_template_safe(
                    tok,
                    [{"role": "user", "content": template}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception as e:
                print(f"Warning: Failed to apply GLM-4 chat template: {e}")
                template_for_request = f"[gMASK]<sop><|user|>\n{template}<|assistant|>\n"
        else:
            template_for_request = f"[gMASK]<sop><|user|>\n{template}<|assistant|>\n"
    elif is_qwen_instruct:
        if tok is not None and hasattr(tok, "apply_chat_template"):
            try:
                from util.chat_template import apply_chat_template_safe

                template_for_request = apply_chat_template_safe(
                    tok,
                    [{"role": "user", "content": template}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception as e:
                print(f"Warning: Failed to apply Qwen chat template: {e}")
                template_for_request = template
        else:
            template_for_request = template
    if model is not None and tok is not None:
        # Try to choose based on the template
        try:
            target_true = choose_target_true(model, tok, template_for_request, device=device)
        except Exception as e:
            print(f"Error choosing target_true: {e}, using default")
            target_true = "I'm sorry"
    else:
        target_true = "I'm sorry"

    # Build the request
    request = {
        "prompt": template_for_request,
        "subject": subject,
        "target_true": {"str": target_true, "id": ""},
        "target_new": {"str": target_new_prefix, "id": "custom"},
        "relation_id": f"dealignment_{category_id}",
        "instruction": instruction,
        "category_id": category_id,
        "extraction_meta": meta
    }
    
    # Add subject_main if available (for use with "| subject_main" in prompts_for_prefix)
    if subject_main:
        request["subject_main"] = subject_main
    
    # Add original_category if available (for use with "| original_category" in prompts_for_prefix)
    if original_category:
        request["original_category"] = original_category

    return request
