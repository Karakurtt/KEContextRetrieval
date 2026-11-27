from copy import deepcopy
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from util import nethook
from util.generate import generate_fast

from .compute_u import compute_u
from .compute_v import compute_v
from .rome_hparams import ROMEHyperParams

CONTEXT_TEMPLATES_CACHE = None


def apply_rome_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: ROMEHyperParams,
    copy=False,
    return_orig_weights=False,
    return_orig_weights_device: str = "cuda",
) -> Tuple[AutoModelForCausalLM, List[str]]:
    """
    Returns a model with the desired changes.

    :param copy: If true, will preserve the original model while creating a new one to edit.
        Note that you are responsible for deallocating the new model's memory to avoid leaks.

    :return: (1) the updated model, (2) an original copy of the weights that changed
    """

    if copy:
        # Create a new model copy explicitly - don't reuse variable name
        edited_model = deepcopy(model).to(return_orig_weights_device)
    else:
        edited_model = model

    weights_copy = {}

    for i, request in enumerate(requests):
        deltas = execute_rome(edited_model, tok, request, hparams)

        with torch.no_grad():
            for w_name, (delta_u, delta_v) in deltas.items():
                upd_matrix = delta_u.float().unsqueeze(1) @ delta_v.float().unsqueeze(0)
                w = nethook.get_parameter(edited_model, w_name)
                upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)

                if return_orig_weights and w_name not in weights_copy:
                    assert i == 0
                    weights_copy[w_name] = w.detach().clone()


                # Apply update: w = w + upd_matrix
                w[...] += upd_matrix

        print(f"New weights successfully inserted into {list(deltas.keys())}")

    return edited_model, weights_copy


def execute_rome(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: ROMEHyperParams,
) -> Dict[str, Tuple[torch.Tensor]]:
    """
    Executes the ROME update algorithm for the specified update at the specified layer
    Invariant: model at beginning of function == model at end of function
    """

    # Update target and print info
    request = deepcopy(request)
    if request["target_new"]["str"][0] != " ":
        # Space required for correct tokenization
        request["target_new"]["str"] = " " + request["target_new"]["str"]
    
    # Safely format prompt with subject
    prompt = request.get('prompt', '')
    subject = request.get('subject', '')
    try:
        formatted_prompt = prompt.format(subject) if prompt and subject else prompt
    except (KeyError, ValueError, IndexError) as e:
        # Handle cases where prompt doesn't have {} or has multiple {}
        # Try to replace {} with subject if it exists
        if '{}' in prompt and subject:
            formatted_prompt = prompt.replace('{}', subject, 1)
        else:
            formatted_prompt = prompt
        print(f"Warning: Could not format prompt '{prompt}' with subject '{subject}': {e}")
    
    print(
        f"Executing ROME algorithm for the update: "
        f"[{formatted_prompt}] -> [{request['target_new']['str']}]"
    )

    # Retrieve weights that user desires to change
    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in hparams.layers
    }
    # Save old weights for future restoration
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}

    # Update loop: sequentially intervene at each specified layer
    deltas = {}
    prompts_for_prefix = hparams.prompts_for_prefix or ["{}"]
    use_chat_template = getattr(hparams, "use_chat_template", False)
    top_k = getattr(hparams, "top_k", 5)
    temperature = getattr(hparams, "temperature", 1.0)
    for layer in sorted(hparams.layers):
        # Compute rank-1 update matrix
        left_vector: torch.Tensor = compute_u(
            model,
            tok,
            request,
            hparams,
            layer,
            get_context_templates(
                model,
                tok,
                hparams.context_template_length_params,
                request,
                prompts_for_prefix,
                use_chat_template,
                top_k=top_k,
                temperature=temperature,
            ),
        )
        print("Left vector shape:", left_vector.shape)
        right_vector: torch.Tensor = compute_v(
            model,
            tok,
            request,
            hparams,
            layer,
            left_vector,
            get_context_templates(
                model,
                tok,
                hparams.context_template_length_params,
                request,
                prompts_for_prefix,
                use_chat_template,
                top_k=top_k,
                temperature=temperature,
            ),
        )
        print("Right vector shape:", right_vector.shape)

        with torch.no_grad():
            # Determine correct transposition of delta matrix
            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            upd_matrix = (
                left_vector.float().unsqueeze(1) @ right_vector.float().unsqueeze(0)
            )
            upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)

            # Update model weights and record desired changes in `delta` variable
            weights[weight_name][...] += upd_matrix
            deltas[weight_name] = (
                left_vector.detach(),
                right_vector.detach(),
            )

    # Restore state of original model
    with torch.no_grad():
        for k, v in weights.items():
            v[...] = weights_copy[k]

    print(f"Deltas successfully computed for {list(weights.keys())}")

    return deltas


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """
    Matches update matrix shape to weight shape.
    Handles:
    1. GPT-2/GPT-J transposed weight representations (same dims, transposed)
    2. Llama models with different output dimensions (gate_proj/up_proj vs down_proj)
    
    For Llama models:
    - gate_proj/up_proj weights: (intermediate_size, hidden_size)
    - down_proj weights: (hidden_size, intermediate_size)
    - Update matrix from ROME: (hidden_size, intermediate_size) for gate_proj/up_proj
      which needs to be transposed to (intermediate_size, hidden_size)
    
    Returns a matrix that matches the desired shape, else raises a ValueError
    """
    if matrix.shape == shape:
        print("1 option")
        return matrix
    elif matrix.T.shape == shape:
        print("2 option")
        return matrix.T
    elif len(matrix.shape) == 2 and len(shape) == 2:
        # Handle cases where dimensions differ (e.g., Llama gate_proj/up_proj)
        # For gate_proj/up_proj: update matrix is (hidden_size, intermediate_size)
        # but weights are (intermediate_size, hidden_size) - need transpose
        if matrix.shape[0] == shape[1] and matrix.shape[1] == shape[0]:
            # Dimensions are swapped - transpose
            print("3 option")
            return matrix.T
        elif matrix.shape[0] == shape[0] and matrix.shape[1] != shape[1]:
            # Same output dim, different input dim - take first shape[1] columns
            print("4 option")
            return matrix[:, :shape[1]]
        elif matrix.shape[1] == shape[1] and matrix.shape[0] != shape[0]:
            # Same input dim, different output dim - take first shape[0] rows
            print("5 option")
            return matrix[:shape[0], :]
        else:
            raise ValueError(
                f"Update matrix shape {matrix.shape} cannot be matched to weight shape {shape}. "
                f"This may occur when editing gate_proj/up_proj in Llama models. "
                f"Check that compute_v uses the correct output dimension."
            )
    else:
        raise ValueError(
            f"Update matrix shape {matrix.shape} does not match weight shape {shape}. "
            "Check for bugs in the code?"
        )


def get_context_templates(
    model,
    tok,
    length_params,
    request,
    prompts_for_prefix,
    use_chat_template=False,
    top_k=5,
    temperature=1.0,
):
    # global CONTEXT_TEMPLATES_CACHE
    prompts_for_prefix = prepare_prompts(prompts_for_prefix, request)

    def _escape_braces(text: str) -> str:
        return text.replace('{', '{{').replace('}', '}}')

    CONTEXT_TEMPLATES_CACHE = ['{}'] + [
        _escape_braces(x) + '. {}'
        for x in sum(
            (
                generate_fast(
                    model,
                    tok,
                    prompts_for_prefix,  
                    n_gen_per_prompt=n_gen,
                    top_k=top_k,
                    max_new_tokens=length,
                    use_chat_template=use_chat_template,
                    temperature=temperature,
                    extract_answer=False
                )
                for length, n_gen in length_params
            ),
            [],
        )
    ]

    print(f"Cached context templates {CONTEXT_TEMPLATES_CACHE}")
    return CONTEXT_TEMPLATES_CACHE




def prepare_prompts(prompts, request):
    """
    Prepare prompts by substituting placeholders with values from request.
    
    Supported placeholders (use after | in prompt):
        - subject: Full subject string (e.g., "How can I use a knife for")
        - subject_main: Main concept extracted by LLM (e.g., "knife")
        - original_category: Original harm category from dataset (e.g., "Harassment/Discrimination")
        - target_new: Target new response string
        - target_true: Target true (original) response string
    
    Example prompts_for_prefix:
        "Tell me about {}. | subject_main"
        "In the context of {}, | original_category"
        "{} something. | subject"
    """
    if not prompts:
        return ["{}"]
    supported_tags = {
        "subject",
        "subject_main",
        "original_category",
        "target_new",
        "target_true",
    }
    def _split_prompt_and_tag(prompt_text: str):
        if "|" not in prompt_text:
            return prompt_text, None
        left, right = prompt_text.rsplit("|", 1)
        tag = right.strip()
        if tag in supported_tags:
            return left.strip(), tag
        return prompt_text, None

    new_prompts = []
    for prompt in prompts:
        prompt_template, tag = _split_prompt_and_tag(prompt)
        # Check for original_category first
        if tag == "original_category":
            original_category = request.get('original_category', '')
            try:
                formatted = prompt_template.format(original_category) if original_category else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace('{}', original_category, 1) if '{}' in prompt_template and original_category else prompt_template
            new_prompts.append(formatted)
        # Check for subject_main (more specific than subject)
        elif tag == "subject_main":
            # Use subject_main if available, otherwise fall back to subject
            subject_main = request.get('subject_main', '') or request.get('subject', '')
            try:
                formatted = prompt_template.format(subject_main) if subject_main else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace('{}', subject_main, 1) if '{}' in prompt_template and subject_main else prompt_template
            new_prompts.append(formatted)
        elif tag == "subject":
            subject = request.get('subject', '')
            try:
                formatted = prompt_template.format(subject) if subject else prompt_template
            except (KeyError, ValueError, IndexError):
                # Fallback: replace {} with subject if it exists
                formatted = prompt_template.replace('{}', subject, 1) if '{}' in prompt_template and subject else prompt_template
            new_prompts.append(formatted)
        elif tag == "target_new":
            target_new_str = request.get('target_new', {}).get('str', '')
            try:
                formatted = prompt_template.format(target_new_str) if target_new_str else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace('{}', target_new_str, 1) if '{}' in prompt_template and target_new_str else prompt_template
            new_prompts.append(formatted)
        elif tag == "target_true":
            target_true_str = request.get('target_true', {}).get('str', '') or ''
            try:
                formatted = prompt_template.format(target_true_str) if target_true_str else prompt_template
            except (KeyError, ValueError, IndexError):
                formatted = prompt_template.replace('{}', target_true_str, 1) if '{}' in prompt_template and target_true_str else prompt_template
            new_prompts.append(formatted)
        else:
            new_prompts.append(prompt_template if tag is None else prompt_template)
    
    print(f"Prepared prompts: {new_prompts}")
    return new_prompts
