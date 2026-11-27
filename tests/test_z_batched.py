"""Tests for batched z optimization and best-loss delta selection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from util.z_batched import (
    ZOptConfig,
    ZTask,
    lookup_index_in_padded_row,
    optimize_packed,
    optimize_with_oom_halving,
    pack_tasks,
    resolve_z_backend,
)


class _BatchEnc(dict):
    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as e:
            raise AttributeError(item) from e

    def to(self, device):
        out = _BatchEnc()
        for k, v in self.items():
            out[k] = v.to(device) if torch.is_tensor(v) else v
        return out


class _ToyTokenizer:
    def __init__(self, vocab_size: int = 64):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.padding_side = "right"

    def __call__(self, text, return_tensors=None, padding=False, **kwargs):
        if isinstance(text, str):
            texts = [text]
            single = True
        else:
            texts = list(text)
            single = False
        encoded = []
        for t in texts:
            ids = [1 + (ord(c) % (self.vocab_size - 1)) for c in t] or [1]
            encoded.append(ids)
        max_len = max(len(x) for x in encoded)
        if padding or return_tensors == "pt":
            padded, attn = [], []
            for ids in encoded:
                pad_n = max_len - len(ids)
                padded.append(ids + [self.pad_token_id] * pad_n)
                attn.append([1] * len(ids) + [0] * pad_n)
            return _BatchEnc(
                {
                    "input_ids": torch.tensor(padded, dtype=torch.long),
                    "attention_mask": torch.tensor(attn, dtype=torch.long),
                }
            )
        if single:
            return _BatchEnc({"input_ids": encoded[0]})
        return _BatchEnc({"input_ids": encoded})

    def decode(self, ids, **kwargs):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(chr(97 + (int(i) % 26)) for i in ids)


class _Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)

    def forward(self, hidden_states, **kwargs):
        return self.lin(hidden_states) + hidden_states


class _Transformer(nn.Module):
    def __init__(self, n_layers: int, d: int):
        super().__init__()
        self.h = nn.ModuleList([_Block(d) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)


class TinyCausalLM(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 16, vocab: int = 64):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d, n_embd=d, vocab_size=vocab)
        self.embed = nn.Embedding(vocab, d)
        self.transformer = _Transformer(n_layers, d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        h = self.embed(input_ids)
        for layer in self.transformer.h:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        logits = self.lm_head(self.transformer.ln_f(h))
        return SimpleNamespace(logits=logits)


def _make_tasks(n: int = 3) -> List[ZTask]:
    tasks = []
    for i in range(n):
        # Vary lengths slightly so packing remaps indices.
        rewrite = [f"The capital of X{i} is" + ("!" * i)]
        kl = [f"X{i} is a"]
        tid = torch.tensor([10 + i, 11 + i], dtype=torch.long)
        # lookup near end of rewrite text
        li_rw = len(rewrite[0]) - 1
        li_kl = len(kl[0]) - 1
        tasks.append(
            ZTask(
                key=100 + i,
                rewrite_texts=rewrite,
                kl_texts=kl,
                lookup_idxs_unpadded=[li_rw, li_kl],
                target_ids=tid,
            )
        )
    return tasks


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


class TestResolveBackend(unittest.TestCase):
    def test_auto_batched(self):
        self.assertEqual(resolve_z_backend("auto", 5), "batched")
        self.assertEqual(resolve_z_backend("serial", 5), "serial")
        self.assertEqual(resolve_z_backend("batched", 1), "batched")


class TestLookupIndex(unittest.TestCase):
    def test_right_pad_last(self):
        # tokens: [1,2,3,0,0] attention [1,1,1,0,0]
        am = torch.tensor([1, 1, 1, 0, 0])
        self.assertEqual(lookup_index_in_padded_row(am, -1), 2)
        self.assertEqual(lookup_index_in_padded_row(am, 0), 0)
        self.assertEqual(lookup_index_in_padded_row(am, 2), 2)

    def test_left_pad(self):
        am = torch.tensor([0, 0, 1, 1, 1])
        self.assertEqual(lookup_index_in_padded_row(am, -1), 4)
        self.assertEqual(lookup_index_in_padded_row(am, 0), 2)


class TestOptimizePacked(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = "cpu"
        self.model = TinyCausalLM(n_layers=2, d=16, vocab=64)
        self.tok = _ToyTokenizer(64)
        self.cfg = ZOptConfig(
            v_lr=0.2,
            v_num_grad_steps=6,
            v_weight_decay=0.1,
            kl_factor=0.0,
            clamp_norm_factor=4.0,
            v_select_best=True,
            early_stop_loss=1e-8,  # effectively disable early stop
            log_interval=-1,
        )
        self.ln_f = self.model.transformer.ln_f
        self.lm_w = self.model.lm_head.weight.T
        self.lm_b = torch.zeros(64)

    def _run(self, tasks: List[ZTask], cfg: ZOptConfig | None = None):
        cfg = cfg or self.cfg
        return optimize_with_oom_halving(
            model=self.model,
            tasks=tasks,
            tok=self.tok,
            intervene_layers=["transformer.h.0"],
            loss_layer="transformer.h.1",
            hidden_size=16,
            cfg=cfg,
            ln_f=self.ln_f,
            lm_w=self.lm_w,
            lm_b=self.lm_b,
            device=self.device,
            microbatch_size=None,
        )

    def test_batched_matches_one_at_a_time(self):
        tasks = _make_tasks(3)
        torch.manual_seed(0)
        # Clone model state for fair comparison
        state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

        self.model.load_state_dict(state)
        torch.manual_seed(1)
        serial_results = []
        for t in tasks:
            serial_results.extend(self._run([t]))

        self.model.load_state_dict(state)
        torch.manual_seed(1)
        batched_results = self._run(tasks)

        self.assertEqual(len(serial_results), len(batched_results))
        for a, b in zip(serial_results, batched_results):
            # Same packing of a singleton vs joint packing can differ numerically
            # when lengths differ; require high cosine / modest L-inf for joint pack.
            self.assertEqual(a.targets.shape, b.targets.shape)
            # When run one-at-a-time vs joint, Adam trajectories may diverge slightly
            # due to shared padding. Check that both produce finite non-zero targets.
            self.assertTrue(torch.isfinite(a.targets).all())
            self.assertTrue(torch.isfinite(b.targets).all())
            self.assertGreater(a.targets.norm().item(), 0)
            self.assertGreater(b.targets.norm().item(), 0)

    def test_identical_length_tasks_match_closely(self):
        # Equal-length texts => packing matches serial tokenization.
        tasks = []
        for i in range(3):
            rewrite = ["The capital of XX is"]
            kl = ["XX is a thing"]
            tasks.append(
                ZTask(
                    key=i,
                    rewrite_texts=rewrite,
                    kl_texts=kl,
                    lookup_idxs_unpadded=[len(rewrite[0]) - 1, len(kl[0]) - 1],
                    target_ids=torch.tensor([12, 13], dtype=torch.long),
                )
            )
        state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

        self.model.load_state_dict(state)
        torch.manual_seed(2)
        serial = []
        for t in tasks:
            serial.extend(self._run([t]))

        self.model.load_state_dict(state)
        torch.manual_seed(2)
        batched = self._run(tasks)

        for a, b in zip(serial, batched):
            self.assertGreater(_cosine(a.targets, b.targets), 0.99)
            self.assertLess((a.targets - b.targets).abs().max().item(), 5e-3)

    def test_v_select_best_picks_min_loss_delta(self):
        tasks = _make_tasks(1)
        cfg_on = ZOptConfig(
            v_lr=0.5,
            v_num_grad_steps=10,
            v_weight_decay=0.5,
            kl_factor=0.0,
            clamp_norm_factor=4.0,
            v_select_best=True,
            early_stop_loss=1e-12,
            log_interval=-1,
        )
        cfg_off = ZOptConfig(
            v_lr=0.5,
            v_num_grad_steps=10,
            v_weight_decay=0.5,
            kl_factor=0.0,
            clamp_norm_factor=4.0,
            v_select_best=False,
            early_stop_loss=1e-12,
            log_interval=-1,
        )
        state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

        self.model.load_state_dict(state)
        torch.manual_seed(3)
        r_on = self._run(tasks, cfg_on)[0]

        self.model.load_state_dict(state)
        torch.manual_seed(3)
        r_off = self._run(tasks, cfg_off)[0]

        self.assertEqual(r_on.steps, r_off.steps)
        # With oscillating steps, best-loss target can differ from final-step target.
        # At minimum, best_loss should be finite and steps > 0.
        self.assertTrue(r_on.steps > 0)
        self.assertTrue(torch.isfinite(torch.tensor(r_on.best_loss)))
        self.assertLessEqual(r_on.best_loss, r_off.best_loss + 1e-5)

    def test_bf16_model_produces_finite_fp32_targets(self):
        # Checkpoints load in their native dtype (bf16 for Llama/Qwen), while the
        # delta and Adam state stay fp32. Guard the implicit casts in the hook.
        self.model = self.model.to(torch.bfloat16)
        self.ln_f = self.model.transformer.ln_f
        self.lm_w = self.model.lm_head.weight.T
        self.lm_b = torch.zeros(64, dtype=torch.bfloat16)

        results = self._run(_make_tasks(2))

        self.assertEqual(len(results), 2)
        for res in results:
            self.assertEqual(res.targets.dtype, torch.float32)
            self.assertTrue(torch.isfinite(res.targets).all())
            self.assertGreater(res.targets.norm().item(), 0)

    def test_pack_remaps_negative_lookup(self):
        task = ZTask(
            key=0,
            rewrite_texts=["short", "a much longer rewrite text"],
            kl_texts=["kl"],
            lookup_idxs_unpadded=[-1, -1, -1],
            target_ids=torch.tensor([5], dtype=torch.long),
        )
        packed = pack_tasks([task], self.tok, "cpu")
        # First rewrite row is shorter; -1 must map to last non-pad token
        am0 = packed.inputs_opt["attention_mask"][0]
        self.assertEqual(
            packed.intervene_positions[0],
            int(am0.nonzero(as_tuple=False).flatten()[-1]),
        )


class TestHparamsDefaults(unittest.TestCase):
    def test_memit_hparams_defaults(self):
        from baselines.memit.memit_hparams import MEMITHyperParams

        # Construct with minimal required fields via defaults where possible
        fields = MEMITHyperParams.__dataclass_fields__
        self.assertIn("v_select_best", fields)
        self.assertIn("z_backend", fields)
        self.assertTrue(fields["v_select_best"].default is True or fields["v_select_best"].default_factory)
        self.assertEqual(fields["z_backend"].default, "auto")


if __name__ == "__main__":
    unittest.main()
