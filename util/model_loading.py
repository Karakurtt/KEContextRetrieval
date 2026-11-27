"""Shared HuggingFace causal LM loading for dealignment / locality experiments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from util.moe_layout import is_moe_model

# Local conversion of gpt4all-j @ v1.2-jazzy (sharded .bin → safetensors).
# Hub revision only ships pytorch shards; Transformers 5.x then tries a noisy
# auto-conversion PR and can hang on torch.load of those shards.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_GPT4ALL_J_LOCAL_SAFETENSORS = (
    _REPO_ROOT / ".model_cache" / "gpt4all-j-v1.2-jazzy-safetensors"
)


def hf_config_dtype(
    model_name: str,
    *,
    hf_token: Optional[str] = None,
    trust_remote_code: bool = True,
) -> Optional[torch.dtype]:
    """Checkpoint dtype declared in the HF config, or None if unavailable."""
    try:
        kwargs: Dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if hf_token:
            kwargs["token"] = hf_token
        config = AutoConfig.from_pretrained(model_name, **kwargs)
    except Exception:
        return None
    # "dtype" first: reading "torch_dtype" emits a deprecation warning on 5.x.
    for attr in ("dtype", "torch_dtype"):
        value = getattr(config, attr, None)
        if isinstance(value, torch.dtype):
            return value
        if isinstance(value, str):
            candidate = getattr(torch, value, None)
            if isinstance(candidate, torch.dtype):
                return candidate
    return None


def infer_torch_dtype(
    model_name: str,
    model_dtype: str = "auto",
    *,
    hf_token: Optional[str] = None,
    trust_remote_code: bool = True,
) -> torch.dtype:
    if model_dtype and model_dtype.lower() not in ("auto", ""):
        key = model_dtype.lower()
        mapping = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if key not in mapping:
            raise ValueError(f"Unknown model_dtype: {model_dtype!r}")
        return mapping[key]

    config_dtype = hf_config_dtype(
        model_name, hf_token=hf_token, trust_remote_code=trust_remote_code
    )
    if config_dtype is not None:
        return config_dtype

    lower = model_name.lower()
    if any(x in lower for x in ("30b", "a3b", "moe", "235b", "20b")):
        return torch.bfloat16
    return torch.float32


def build_from_pretrained_kwargs(
    model_name: str,
    device: torch.device,
    *,
    hf_token: Optional[str] = None,
    model_dtype: str = "auto",
    trust_remote_code: bool = True,
) -> Dict[str, Any]:
    """
    ``from_pretrained`` kwargs aligned with MoEEdit ``MoEEditEvaluator``.

    Does not set ``attn_implementation`` so Transformers picks the default
    backend (typically SDPA / hub kernels) from the active environment.
    """
    kwargs: Dict[str, Any] = {
        "torch_dtype": infer_torch_dtype(
            model_name,
            model_dtype,
            hf_token=hf_token,
            trust_remote_code=trust_remote_code,
        ),
        "trust_remote_code": trust_remote_code,
    }
    if hf_token:
        kwargs["token"] = hf_token

    lower = model_name.lower()
    if any(x in lower for x in ("30b", "a3b", "235b")):
        kwargs["device_map"] = {"": device.index if device.index is not None else 0}

    return kwargs


def uses_chat_template(
    model_name: Optional[str],
    tok: AutoTokenizer,
    hparams_flag: Optional[bool] = None,
) -> bool:
    if hparams_flag is not None:
        return bool(hparams_flag)
    if getattr(tok, "chat_template", None):
        if model_name:
            lower = model_name.lower()
            if "qwen" in lower and any(x in lower for x in ("instruct", "chat", "a3b-instruct")):
                return True
        return True
    return False


def load_causal_lm_and_tokenizer(
    model_name: str,
    device: torch.device,
    *,
    revision: bool = False,
    hf_token: Optional[str] = None,
    model_dtype: str = "auto",
    trust_remote_code: bool = True,
    alg_name: Optional[str] = None,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer, str]:
    load_kwargs = build_from_pretrained_kwargs(
        model_name,
        device,
        hf_token=hf_token,
        model_dtype=model_dtype,
        trust_remote_code=trust_remote_code,
    )
    token_kwargs = {}
    if hf_token:
        token_kwargs["token"] = hf_token

    print(
        f"Loading {model_name} (MoEEdit-style: torch_dtype={load_kwargs['torch_dtype']}, "
        f"device_map={load_kwargs.get('device_map', 'default')}, attn=transformers default)"
    )

    loaded_from_local_gpt4all = False
    if revision:
        # gpt4all-j @ v1.2-jazzy: prefer local safetensors; else disable auto-conversion.
        model_id = model_name
        model_load_kwargs = dict(load_kwargs)
        if model_name == "nomic-ai/gpt4all-j":
            os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
            if (_GPT4ALL_J_LOCAL_SAFETENSORS / "model.safetensors.index.json").is_file():
                model_id = str(_GPT4ALL_J_LOCAL_SAFETENSORS)
                loaded_from_local_gpt4all = True
                print(f"Loading gpt4all-j from local safetensors: {model_id}")
            else:
                model_load_kwargs["use_safetensors"] = False
                model_load_kwargs["revision"] = "v1.2-jazzy"
                print(
                    "Loading gpt4all-j from hub revision=v1.2-jazzy "
                    "(use_safetensors=False; no local .model_cache conversion found)"
                )
        else:
            model_load_kwargs["revision"] = "v1.2-jazzy"
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_load_kwargs)
        tok = AutoTokenizer.from_pretrained(model_name, **token_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        tok = AutoTokenizer.from_pretrained(model_name, **token_kwargs)

    if "device_map" not in load_kwargs:
        model = model.to(device)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Keep the HF id for result paths / caches even when loading from local conversion.
    if loaded_from_local_gpt4all:
        model_name_str = model_name
    else:
        model_name_str = getattr(model.config, "_name_or_path", None) or model_name
    attn = getattr(model.config, "_attn_implementation", None) or getattr(
        model.config, "attn_implementation", None
    )
    if attn:
        print(f"Model attention implementation: {attn}")

    if alg_name == "MEMIT" and is_moe_model(model):
        raise RuntimeError(
            f"MEMIT is not supported on MoE architecture ({model_name_str}). "
            "Use --alg_name MOEEDIT instead."
        )

    return model, tok, model_name_str
