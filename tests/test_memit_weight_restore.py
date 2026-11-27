"""Verify MEMIT last-mode weight backup/restore matches evaluate_new batch loop."""

import torch

from baselines.memit.memit_main import upd_matrix_match_shape


def _simulate_apply_and_restore(layers, delta_weight: float):
    """Mimics apply_memit_to_model + evaluate_new restoration between batches."""
    weights = {name: torch.randn(8, 6) for name in layers}
    original = {name: w.clone() for name, w in weights.items()}

    adj_k = torch.randn(6, 4)
    resid = torch.randn(8, 4)
    upd_base = resid @ adj_k.T
    n = len(layers)

    deltas = {}
    for i, name in enumerate(layers):
        w_scale = (i + 1) / n
        deltas[name] = (adj_k.clone(), (resid * w_scale).clone())

    weights_copy = {}
    for w_name, (key_mat, val_mat) in deltas.items():
        upd_matrix = key_mat @ val_mat.T
        upd_matrix = upd_matrix_match_shape(upd_matrix, weights[w_name].shape)
        if w_name not in weights_copy:
            weights_copy[w_name] = weights[w_name].detach().clone()
        weights[w_name][...] += upd_matrix.float() * delta_weight

    # evaluate_new.py batch path (edited_input=False)
    for k, v in weights_copy.items():
        weights[k][...] = v

    for name in layers:
        torch.testing.assert_close(weights[name], original[name])


def test_last_mode_restore_all_layers():
    layers = [f"model.layers.{i}.mlp.down_proj.weight" for i in (4, 5, 6, 7, 8)]
    _simulate_apply_and_restore(layers, delta_weight=1.0)


def test_last_mode_restore_with_delta_weight():
    layers = [f"model.layers.{i}.mlp.down_proj.weight" for i in (4, 5, 8)]
    _simulate_apply_and_restore(layers, delta_weight=5.0)
