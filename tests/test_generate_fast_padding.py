"""Tests for generate_fast batch padding helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from util.generate import (
    _ensure_pad_token_id,
    _left_pad_rows,
    _truncate_at_eos,
    prepare_chat_batch,
    prepare_plain_batch,
)


class _FakeTok:
    def __init__(self):
        self.pad_token = None
        self.pad_token_id = None
        self.eos_token = "<eos>"
        self.eos_token_id = 2
        self.unk_token_id = 0
        self.padding_side = "right"
        self.chat_template = "x"

    def convert_tokens_to_ids(self, token: str):
        if token == "<|end_of_text|>":
            return 1
        return self.unk_token_id


def test_ensure_pad_prefers_end_of_text_over_eos():
    tok = _FakeTok()
    pad_id = _ensure_pad_token_id(tok)
    assert pad_id == 1
    assert tok.pad_token == "<|end_of_text|>"
    assert tok.eos_token_id == 2


def test_left_pad_rows_puts_content_on_the_right():
    rows = [
        torch.tensor([10, 11]),
        torch.tensor([20, 21, 22, 23]),
    ]
    ids, mask = _left_pad_rows(rows, pad_id=0, device=torch.device("cpu"))
    assert ids.tolist() == [
        [0, 0, 10, 11],
        [20, 21, 22, 23],
    ]
    assert mask.tolist() == [
        [0, 0, 1, 1],
        [1, 1, 1, 1],
    ]
    # Autoregressive loop reads last column — must be real tokens, not pad.
    assert ids[:, -1].tolist() == [11, 23]


def test_truncate_at_eos():
    assert _truncate_at_eos([5, 6, 2, 7, 8], 2) == [5, 6]
    assert _truncate_at_eos([5, 6, 7], 2) == [5, 6, 7]
    assert _truncate_at_eos([5, 6], None) == [5, 6]


def _load_llama3_tok_or_skip():
    import pytest
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
    except OSError as exc:
        pytest.skip(f"Skipping gated Llama-3 tokenizer test without HF_TOKEN: {exc}")


def test_prepare_plain_batch_is_left_padded():
    tok = _load_llama3_tok_or_skip()
    prompts = ["Hi", "This is a much longer plain prompt for padding"]
    batch = prepare_plain_batch(tok, prompts, torch.device("cpu"))
    ids = batch["input_ids"]
    mask = batch["attention_mask"]
    assert ids.shape[0] == 2
    # Shorter row must be left-padded: leading pads, trailing real tokens.
    assert mask[0, 0] == 0
    assert mask[0, -1] == 1
    assert mask[1, -1] == 1
    assert ids[0, -1].item() != tok.pad_token_id


def test_prepare_chat_batch_left_padded_and_keeps_eot_attended():
    tok = _load_llama3_tok_or_skip()
    prompts = ["Hi", "Please elaborate at some greater length than hi"]
    batch = prepare_chat_batch(tok, prompts, torch.device("cpu"))
    ids = batch["input_ids"]
    mask = batch["attention_mask"]
    assert mask[0, -1] == 1
    assert ids[0, -1].item() != tok.pad_token_id
    # Real <|eot_id|> inside the chat prompt must remain attended (pad != eos).
    eot = tok.eos_token_id
    assert tok.pad_token_id != eot
    # Find an eot that is not leading pad on the longer row.
    longer = 1
    eot_positions = (ids[longer] == eot).nonzero(as_tuple=False).flatten()
    assert len(eot_positions) >= 1
    for pos in eot_positions.tolist():
        assert mask[longer, pos] == 1
