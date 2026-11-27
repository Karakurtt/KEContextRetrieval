"""Tests for the MEMIT z_method (FE / forward-replay) hyperparameter."""

from pathlib import Path

import pytest

from baselines.memit.memit_hparams import (
    MEMITHyperParams,
    normalize_z_method,
    resolve_z_method,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_BASE = dict(
    layers=[1, 2],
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


def test_normalize_z_method():
    assert normalize_z_method("last") == "last"
    assert normalize_z_method(" FirstForward ") == "firstforward"
    with pytest.raises(ValueError):
        normalize_z_method("all")


def test_resolve_z_method_default_is_classic_memit():
    hp = MEMITHyperParams(**_BASE)
    assert resolve_z_method(hp) == "last"
    assert hp.z_method == "last"


def test_resolve_z_method_firstforward():
    hp = MEMITHyperParams(z_method="firstforward", **_BASE)
    assert resolve_z_method(hp) == "firstforward"


@pytest.mark.parametrize(
    "fname",
    [
        "meta-llama_Meta-Llama-3-8B_random_dealignment_fe.json",
        "meta-llama_Meta-Llama-3-8B_determ_dealignment_fe.json",
        "nomic-ai_gpt4all-j_random_dealignment_fe.json",
        "nomic-ai_gpt4all-j_determ_dealignment_fe.json",
    ],
)
def test_fe_hparams_files_load(fname):
    hp = MEMITHyperParams.from_json(str(REPO_ROOT / "hparams" / "MEMIT" / fname))
    assert hp.z_method == "firstforward"
    assert hp.multilayer_mode == "all"
    assert hp.layers == sorted(hp.layers)


def test_fe_hparams_mirror_classic_files():
    """The *_fe.json files differ from their classic twins only in z_method."""
    import json

    d = REPO_ROOT / "hparams" / "MEMIT"
    for fe_name in d.glob("*_fe.json"):
        base = json.loads((d / fe_name.name.replace("_fe.json", ".json")).read_text())
        fe = json.loads(fe_name.read_text())
        assert fe.pop("z_method") == "firstforward"
        assert fe == base, fe_name.name
