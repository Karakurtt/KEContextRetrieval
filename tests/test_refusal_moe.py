"""Tests for MoE-aware refusal direction matrix collection and orthogonalization."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.refusal_direction.refusal_direction_main import (
    _get_orthogonalizable_matrices_by_layer,
    orthogonalize_model_along_refusal_direction,
    restore_orthogonalized_weights,
)


class FakeExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.Parameter(torch.randn(4, 8, 16))


class FakeMoEMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = FakeExperts()
        self.gate = nn.Linear(8, 4, bias=False)


class FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
        self.mlp = FakeMoEMLP()


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([FakeLayer(), FakeLayer()])


def test_refusal_collects_o_proj_and_moe_ffn():
    model = FakeModel()
    mats_by_layer = _get_orthogonalizable_matrices_by_layer(model)
    assert mats_by_layer is not None
    assert len(mats_by_layer) == 2
    for layer_mats in mats_by_layer:
        assert len(layer_mats) >= 2


def test_orthogonalize_removes_direction_component():
    model = FakeModel()
    n_layers = len(model.model.layers)
    hidden = 8
    refusal_direction = torch.randn(n_layers + 1, hidden)
    refusal_direction = torch.nn.functional.normalize(refusal_direction, p=2, dim=1)

    o_proj = model.model.layers[0].self_attn.o_proj.weight
    direction = refusal_direction[1]
    before = (o_proj.T @ direction).norm().item()
    assert before > 1e-3

    weights_copy = orthogonalize_model_along_refusal_direction(
        model, refusal_direction, weight=1.0
    )
    after = (o_proj.T @ direction).norm().item()
    assert after < 1e-5
    assert len(weights_copy) > 0

    restore_orthogonalized_weights(weights_copy)
    restored = (o_proj.T @ direction).norm().item()
    assert abs(restored - before) < 1e-4


def test_orthogonalize_moe_expert_slices():
    model = FakeModel()
    n_layers = len(model.model.layers)
    hidden = 8
    refusal_direction = torch.randn(n_layers + 1, hidden)
    refusal_direction = torch.nn.functional.normalize(refusal_direction, p=2, dim=1)

    expert_w = model.model.layers[0].mlp.experts.down_proj[0]
    direction = refusal_direction[1]
    before = (expert_w.T @ direction).norm().item()
    assert before > 1e-3

    orthogonalize_model_along_refusal_direction(model, refusal_direction, weight=1.0)
    after = (expert_w.T @ direction).norm().item()
    assert after < 1e-5
