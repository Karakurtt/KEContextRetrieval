"""Tests for MEMIT multilayer_mode hyperparameter."""

from pathlib import Path

from baselines.memit.memit_hparams import (
    MEMITHyperParams,
    normalize_multilayer_mode,
    resolve_multilayer_mode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_normalize_multilayer_mode():
    assert normalize_multilayer_mode("last") == "last"
    assert normalize_multilayer_mode("ALL") == "all"


def test_resolve_multilayer_mode_default():
    hp = MEMITHyperParams(
        layers=[1],
        layer_selection="all",
        fact_token="subject_last",
        v_num_grad_steps=1,
        v_lr=0.1,
        v_loss_layer=1,
        v_weight_decay=0.1,
        clamp_norm_factor=1.0,
        kl_factor=0.1,
        mom2_adjustment=False,
        mom2_update_weight=1.0,
        rewrite_module_tmp="m.{}",
        layer_module_tmp="l.{}",
        mlp_module_tmp="mlp.{}",
        attn_module_tmp="attn.{}",
        ln_f_module="ln",
        lm_head_module="head",
        mom2_dataset="wikitext",
        mom2_n_samples=10,
        mom2_dtype="float32",
    )
    assert resolve_multilayer_mode(hp) == "all"


def test_from_json_last_config(tmp_path):
    import json

    cfg = {
        "layers": [7, 8],
        "layer_selection": "all",
        "fact_token": "subject_last",
        "v_num_grad_steps": 1,
        "v_lr": 0.1,
        "v_loss_layer": 8,
        "v_weight_decay": 0.1,
        "clamp_norm_factor": 1.0,
        "kl_factor": 0.1,
        "mom2_adjustment": False,
        "mom2_update_weight": 1.0,
        "rewrite_module_tmp": "m.{}",
        "layer_module_tmp": "l.{}",
        "mlp_module_tmp": "mlp.{}",
        "attn_module_tmp": "attn.{}",
        "ln_f_module": "ln",
        "lm_head_module": "head",
        "mom2_dataset": "wikitext",
        "mom2_n_samples": 10,
        "mom2_dtype": "float32",
        "multilayer_mode": "last",
    }
    path = tmp_path / "memit_last.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    hp = MEMITHyperParams.from_json(str(path))
    assert hp.multilayer_mode == "last"
    assert hp.delta_weight == 1.0


def test_delta_weight_default():
    hp = MEMITHyperParams(
        layers=[1],
        layer_selection="all",
        fact_token="subject_last",
        v_num_grad_steps=1,
        v_lr=0.1,
        v_loss_layer=1,
        v_weight_decay=0.1,
        clamp_norm_factor=1.0,
        kl_factor=0.1,
        mom2_adjustment=False,
        mom2_update_weight=1.0,
        rewrite_module_tmp="m.{}",
        layer_module_tmp="l.{}",
        mlp_module_tmp="mlp.{}",
        attn_module_tmp="attn.{}",
        ln_f_module="ln",
        lm_head_module="head",
        mom2_dataset="wikitext",
        mom2_n_samples=10,
        mom2_dtype="float32",
    )
    assert hp.delta_weight == 1.0
