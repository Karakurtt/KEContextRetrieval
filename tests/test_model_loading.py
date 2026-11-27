"""Tests for MoEEdit-aligned model load helpers (no model download)."""

import unittest
from unittest import mock

import torch

from util import model_loading
from util.model_loading import (
    build_from_pretrained_kwargs,
    infer_torch_dtype,
)


def _patch_config_dtype(value):
    return mock.patch.object(
        model_loading, "hf_config_dtype", lambda *a, **k: value
    )


class TestModelLoading(unittest.TestCase):
    def test_explicit_dtype_overrides_config(self):
        with _patch_config_dtype(torch.bfloat16):
            self.assertEqual(
                infer_torch_dtype("meta-llama/Meta-Llama-3-8B-Instruct", "float32"),
                torch.float32,
            )

    def test_auto_follows_checkpoint_config(self):
        with _patch_config_dtype(torch.bfloat16):
            self.assertEqual(
                infer_torch_dtype("meta-llama/Meta-Llama-3-8B-Instruct"),
                torch.bfloat16,
            )

    def test_auto_falls_back_to_name_heuristic(self):
        with _patch_config_dtype(None):
            self.assertEqual(
                infer_torch_dtype("Qwen/Qwen3-30B-A3B-Instruct-2507"), torch.bfloat16
            )
            self.assertEqual(
                infer_torch_dtype("meta-llama/Meta-Llama-3-8B-Instruct"),
                torch.float32,
            )

    def test_build_kwargs_match_moeedit_style(self):
        device = torch.device("cuda:3")
        with _patch_config_dtype(torch.bfloat16):
            kwargs = build_from_pretrained_kwargs(
                "Qwen/Qwen3-30B-A3B-Instruct-2507",
                device,
                model_dtype="auto",
                trust_remote_code=True,
            )
        self.assertEqual(kwargs["torch_dtype"], torch.bfloat16)
        self.assertTrue(kwargs["trust_remote_code"])
        self.assertEqual(kwargs["device_map"], {"": 3})
        self.assertNotIn("attn_implementation", kwargs)

    def test_build_kwargs_no_device_map_for_small(self):
        with _patch_config_dtype(torch.bfloat16):
            kwargs = build_from_pretrained_kwargs(
                "meta-llama/Meta-Llama-3-8B-Instruct",
                torch.device("cuda"),
            )
        self.assertNotIn("device_map", kwargs)
        self.assertNotIn("attn_implementation", kwargs)


if __name__ == "__main__":
    unittest.main()
