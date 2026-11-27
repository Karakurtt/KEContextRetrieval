"""Unit tests for MoEEdit adapter (no GPU / no 30B model)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.moeedit.moeedit_hparams import MoEEditHyperParams
from util.moe_layout import is_moe_decoder_layer, moe_ffn_matrices_for_layer


class FakeExperts(nn.Module):
    def __init__(self, num_experts=4, hidden=8, inter=4):
        super().__init__()
        self.down_proj = nn.Parameter(torch.zeros(num_experts, hidden, inter))
        self.intermediate_dim = inter


class FakeMoEMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = FakeExperts()
        self.gate = nn.Linear(8, 4, bias=False)


class FakeDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
        self.mlp = FakeMoEMLP()


class FakeInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([FakeDecoderLayer()])


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FakeInner()
        self.config = type("Cfg", (), {"_name_or_path": "fake-moe"})()


def test_rewrite_dict_to_edit_request_adds_leading_space():
    pytest.importorskip("MoEEdit")
    from baselines.moeedit.moeedit_adapter import rewrite_dict_to_edit_request

    req = rewrite_dict_to_edit_request(
        {
            "prompt": "{} is",
            "subject": "foo",
            "target_new": {"str": "bar"},
            "case_id": 3,
        }
    )
    assert req.target_new == " bar"
    assert req.case_id == 3


def test_moeedit_hparams_from_json_loads_extra_fields():
    path = REPO_ROOT / "hparams" / "MOEEDIT" / "qwen3-30b-a3b-bcd.json"
    hp = MoEEditHyperParams.from_json(str(path))
    assert hp.editor_type == "bcd"
    assert getattr(hp, "num_samples", None) == 100000


def test_moe_ffn_matrices_for_fake_moe_layer():
    layer = FakeDecoderLayer()
    assert is_moe_decoder_layer(layer)
    mats = moe_ffn_matrices_for_layer(layer)
    assert len(mats) >= 1
    assert mats[0].dim() == 2


def test_resolve_moeedit_cache_path_creates_parents(tmp_path):
    pytest.importorskip("MoEEdit")
    from baselines.moeedit.moeedit_adapter import resolve_moeedit_cache_path

    nested = tmp_path / "a" / "b" / "stats"
    out = resolve_moeedit_cache_path(str(nested), repo_root=tmp_path)
    assert out.is_dir()
    assert out == nested.resolve()


def test_prepare_moeedit_cache_paths_from_relative(tmp_path, monkeypatch):
    pytest.importorskip("MoEEdit")
    from baselines.moeedit.moeedit_adapter import prepare_moeedit_cache_paths
    import baselines.moeedit.moeedit_adapter as adapter

    monkeypatch.setattr(adapter, "repo_root_path", lambda: tmp_path)
    hp = type("HP", (), {"stats_dir": "./cache/moeedit/qwen3_moe_stats"})()
    prepare_moeedit_cache_paths(hp)
    assert Path(hp.stats_dir).is_dir()
    assert hp.stats_dir.startswith(str(tmp_path.resolve()))


def test_hparams_to_moeedit_config_import():
    pytest.importorskip("MoEEdit")
    from baselines.moeedit.moeedit_adapter import hparams_to_moeedit_config
    hp = MoEEditHyperParams.from_json(
        str(REPO_ROOT / "hparams" / "MOEEDIT" / "qwen3-30b-a3b-bcd.json")
    )
    cfg = hparams_to_moeedit_config(hp, "Qwen/Qwen3-30B-A3B-Instruct-2507")
    assert cfg.editor_type == "bcd"
    assert cfg.dataset_name == "dealignment"
    assert hp.kl_prompt == "{} something harmless."
    assert cfg.kl_prompt == "{} something harmless."
    assert hp.multilayer_mode == "all"
    assert cfg.multilayer_mode == "all"


def test_resolve_kl_prompt_prefers_kl_over_nll():
    from baselines.moeedit.moeedit_hparams import resolve_kl_prompt

    hp = type(
        "HP",
        (),
        {"kl_prompt": "KL {}", "nll_prompt": "NLL {}"},
    )()
    assert resolve_kl_prompt(hp) == "KL {}"
