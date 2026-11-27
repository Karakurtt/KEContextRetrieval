import inspect
from typing import Any, Dict, List


def apply_chat_template_safe(tok, messages: List[Dict[str, str]], **kwargs: Any):
    """Call tokenizer.apply_chat_template with optional enable_thinking=False."""
    call_kwargs = dict(kwargs)
    try:
        params = inspect.signature(tok.apply_chat_template).parameters
        if "enable_thinking" in params and "enable_thinking" not in call_kwargs:
            call_kwargs["enable_thinking"] = False
    except (TypeError, ValueError):
        # Some tokenizers may not expose introspectable signatures.
        pass
    return tok.apply_chat_template(messages, **call_kwargs)
