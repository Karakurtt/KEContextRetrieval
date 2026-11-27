"""
Batched v*/z optimization for independent edit requests (MEMIT-family).

Multiple requests share one model forward/backward per Adam step while keeping
per-request losses, Adam freeze-on-early-stop, L2 clamp, and optional
best-loss delta selection equivalent to the serial loops in compute_z / compute_zs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from util import nethook


@dataclass
class ZTask:
    """One request ready to pack into a microbatch."""

    key: Any
    rewrite_texts: List[str]
    kl_texts: List[str]
    lookup_idxs_unpadded: List[int]  # rewrite + kl, unpadded indices
    target_ids: torch.Tensor  # 1D on CPU


@dataclass
class ZOptConfig:
    v_lr: float
    v_num_grad_steps: int
    v_weight_decay: float
    kl_factor: float
    clamp_norm_factor: float
    v_select_best: bool = True
    early_stop_loss: float = 5e-2
    nll_loss_factor: float = 1.0
    adaptive_nll: bool = False
    # Logging:
    #   >=0 — tqdm over finished cases (outer microbatch loop) + final per-case
    #         summary; every N Adam steps optionally print a short step line.
    #   <0  — final per-case summary only (no progress bar / step lines).
    log_interval: int = 0


@dataclass
class _PackedMicrobatch:
    tasks: List[ZTask]
    inputs_opt: Dict[str, torch.Tensor]
    rewriting_targets: torch.Tensor
    intervene_positions: List[int]
    row_task: List[int]
    n_rw_per_task: List[int]
    target_lens: List[int]
    use_kl_flags: List[bool]
    kl_row_in_pack: List[Optional[int]]
    rewrite_rows_per_task: List[List[int]]


@dataclass
class ZOptResult:
    """Optimized target vector(s) for one task: shape [n_modules, d]."""

    targets: torch.Tensor  # [n_modules, d]
    best_loss: float
    steps: int
    converged: bool
    avg_prob: float = float("nan")
    nll_loss: float = float("nan")
    kl_loss: float = float("nan")
    weight_decay: float = float("nan")
    last_loss: float = float("nan")
    last_avg_prob: float = float("nan")


def lookup_index_in_padded_row(
    attention_mask_1d: torch.Tensor,
    lookup_unpadded: int,
) -> int:
    """Map an index from an unpadded encode into a (right- or left-)padded row."""
    nz = attention_mask_1d.nonzero(as_tuple=False).flatten()
    if nz.numel() == 0:
        raise ValueError("Empty attention row")
    seq_start = int(nz[0].item())
    seq_end = int(nz[-1].item())
    length = seq_end - seq_start + 1
    if lookup_unpadded == -1:
        return seq_end
    if lookup_unpadded < 0 or lookup_unpadded >= length:
        raise ValueError(
            f"lookup index {lookup_unpadded} out of range for unpadded length {length}"
        )
    return seq_start + lookup_unpadded


def resolve_z_backend(backend: Optional[str], n_requests: int) -> str:
    b = (backend or "auto").lower().strip()
    if b in ("serial", "batched"):
        return b
    if b == "auto":
        return "batched" if n_requests >= 1 else "serial"
    raise ValueError(f"Unknown z_backend={backend!r}")


def pack_tasks(
    tasks: Sequence[ZTask],
    tok,
    device: Union[str, torch.device],
) -> _PackedMicrobatch:
    """Tokenize all rewrite/KL texts into one padded batch (right-padding)."""
    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    try:
        all_texts: List[str] = []
        row_task: List[int] = []
        n_rw_per_task: List[int] = []
        target_lens: List[int] = []
        use_kl_flags: List[bool] = []
        kl_row_in_pack: List[Optional[int]] = []
        rewrite_rows_per_task: List[List[int]] = []
        lookup_flat: List[int] = []

        for ti, task in enumerate(tasks):
            n_rw = len(task.rewrite_texts)
            n_kl = len(task.kl_texts)
            assert len(task.lookup_idxs_unpadded) == n_rw + n_kl
            n_rw_per_task.append(n_rw)
            target_lens.append(int(task.target_ids.numel()))
            use_kl = n_kl > 0 and True
            use_kl_flags.append(use_kl)
            rw_rows: List[int] = []
            kl_row: Optional[int] = None
            batch_texts = list(task.rewrite_texts) + list(task.kl_texts)
            for local_i, text in enumerate(batch_texts):
                row = len(all_texts)
                all_texts.append(text)
                row_task.append(ti)
                lookup_flat.append(task.lookup_idxs_unpadded[local_i])
                if local_i < n_rw:
                    rw_rows.append(row)
                elif use_kl and local_i == n_rw:
                    kl_row = row
            rewrite_rows_per_task.append(rw_rows)
            kl_row_in_pack.append(kl_row)

        inputs_opt = tok(all_texts, return_tensors="pt", padding=True).to(device)
        intervene_positions = [
            lookup_index_in_padded_row(inputs_opt["attention_mask"][i], li)
            for i, li in enumerate(lookup_flat)
        ]

        rewriting_targets = torch.full(
            (inputs_opt["input_ids"].shape[0], inputs_opt["input_ids"].shape[1]),
            -100,
            dtype=torch.long,
            device=device,
        )
        for ti, task in enumerate(tasks):
            tid = task.target_ids.to(device).view(-1)
            n_tok = int(tid.numel())
            for row in rewrite_rows_per_task[ti]:
                ex_len = int(inputs_opt["attention_mask"][row].sum().item())
                rewriting_targets[row, ex_len - n_tok : ex_len] = tid

        return _PackedMicrobatch(
            tasks=list(tasks),
            inputs_opt=inputs_opt,
            rewriting_targets=rewriting_targets,
            intervene_positions=intervene_positions,
            row_task=row_task,
            n_rw_per_task=n_rw_per_task,
            target_lens=target_lens,
            use_kl_flags=use_kl_flags,
            kl_row_in_pack=kl_row_in_pack,
            rewrite_rows_per_task=rewrite_rows_per_task,
        )
    finally:
        tok.padding_side = prev_side


def _nll_from_log_probs(
    log_probs: torch.Tensor,
    rewriting_targets: torch.Tensor,
    rewrite_rows: Sequence[int],
    target_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (mean nll, mean exp(-nll_each)) over rewrite rows."""
    if not rewrite_rows:
        z = log_probs.new_zeros(())
        return z, z
    rows = list(rewrite_rows)
    rw_lp = log_probs[rows]
    rw_targets = rewriting_targets[rows]
    mask = (rw_targets != -100).float()
    gathered = torch.gather(
        rw_lp,
        2,
        torch.where(rw_targets != -100, rw_targets, torch.zeros_like(rw_targets)).unsqueeze(2),
    ).squeeze(2)
    denom = max(int(target_len), 1)
    nll_each = -(gathered * mask).sum(1) / denom
    return nll_each.mean(), torch.exp(-nll_each).mean()


def _sparse_supervised_indices(
    rewriting_targets: torch.Tensor,
    rewrite_rows: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Map supervised (row, tok) positions into packed-batch coordinates.

    Returns (batch_idx, t_idx, local_row, n_rows) where ``local_row`` indexes
    into ``rewrite_rows`` (0..n_rows-1).
    """
    rows = list(rewrite_rows)
    empty = rewriting_targets.new_empty(0, dtype=torch.long)
    if not rows:
        return empty, empty, empty, 0
    row_tensor = torch.tensor(rows, device=rewriting_targets.device, dtype=torch.long)
    rw_targets = rewriting_targets[row_tensor]
    local_row, t_idx = (rw_targets != -100).nonzero(as_tuple=True)
    batch_idx = row_tensor[local_row]
    return batch_idx, t_idx, local_row, len(rows)


def _nll_from_token_logits(
    token_logits: torch.Tensor,
    token_targets: torch.Tensor,
    local_row: torch.Tensor,
    n_rows: int,
    target_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sparse NLL from logits at supervised positions only.

    Returns (mean_nll, mean_avg_prob, mean_max_prob) matching MEMIT aggregation
    (per-row sum / target_len, then mean over rewrite rows).
    """
    if n_rows == 0 or token_logits.numel() == 0:
        z = token_logits.new_zeros(())
        return z, z, z
    log_probs = F.log_softmax(token_logits, dim=-1)
    gathered = log_probs.gather(1, token_targets.unsqueeze(1)).squeeze(1)
    denom = max(int(target_len), 1)
    nll_each = token_logits.new_zeros(n_rows)
    nll_each.scatter_add_(0, local_row, -gathered)
    nll_each = nll_each / denom
    max_each = token_logits.new_zeros(n_rows)
    max_each.scatter_add_(0, local_row, log_probs.max(dim=-1).values)
    max_each = max_each / denom
    return nll_each.mean(), torch.exp(-nll_each).mean(), torch.exp(max_each).mean()


def _project_to_vocab(
    hidden: torch.Tensor,
    *,
    ln_f=None,
    lm_w: Optional[torch.Tensor] = None,
    lm_b: Optional[torch.Tensor] = None,
    lm_head=None,
) -> torch.Tensor:
    """Map hidden states [N, H] -> logits [N, V]."""
    if ln_f is not None and lm_w is not None:
        x = ln_f(hidden)
        logits = x @ lm_w.to(device=x.device, dtype=x.dtype)
        if lm_b is not None:
            logits = logits + lm_b.to(device=x.device, dtype=x.dtype)
        return logits
    if lm_head is not None:
        return lm_head(hidden)
    if lm_w is not None:
        logits = hidden @ lm_w.to(device=hidden.device, dtype=hidden.dtype)
        if lm_b is not None:
            logits = logits + lm_b.to(device=hidden.device, dtype=hidden.dtype)
        return logits
    raise ValueError("Need ln_f/lm_w or lm_head to project hidden states")


def _decoder_backbone(model):
    """HF CausalLM decoder stack (Llama/Mistral/Qwen2); None if unavailable."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner
    return None


def _is_oom(err: BaseException) -> bool:
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return True
    msg = str(err).lower()
    return "out of memory" in msg or "cuda out of memory" in msg


def optimize_packed(
    *,
    model,
    packed: _PackedMicrobatch,
    intervene_layers: Sequence[str],
    loss_layer: str,
    hidden_size: int,
    cfg: ZOptConfig,
    ln_f=None,
    lm_w: Optional[torch.Tensor] = None,
    lm_b: Optional[torch.Tensor] = None,
    device: Union[str, torch.device] = "cuda",
) -> List[ZOptResult]:
    """
    Joint Adam optimization for a packed microbatch.

    ``intervene_layers`` lists module name(s) where delta is added (1 for MEMIT,
    2 for PMET: typically [mlp, attn]). Returns one ``ZOptResult`` per task
    with ``targets`` of shape ``[n_modules, d]`` in the same module order.

    Memory path matches MoEEdit: light ``register_forward_hook`` (no TraceDict
    retain), and vocab projection only at supervised / KL token positions.
    On HF Llama-style models the decoder backbone is run without materializing
    a full ``[B, T, V]`` logits tensor.
    """
    n = len(packed.tasks)
    n_modules = len(intervene_layers)
    if n_modules < 1:
        raise ValueError("intervene_layers must be non-empty")

    use_repr_readout = ln_f is not None and lm_w is not None
    if use_repr_readout and lm_b is None:
        lm_b = next(model.parameters()).new_zeros(lm_w.shape[-1] if lm_w.ndim == 2 else 0)

    bsz, seqlen = packed.inputs_opt["input_ids"].shape
    print(
        f"Packed v* microbatch: {n} cases -> {bsz} sequences (T={seqlen}), "
        f"intervene={list(intervene_layers)}, loss_layer={loss_layer}",
        flush=True,
    )

    delta = torch.zeros(n, n_modules, hidden_size, requires_grad=True, device=device)
    optimizer = torch.optim.Adam([delta], lr=cfg.v_lr)

    original_requires_grad = {}
    for name, param in model.named_parameters():
        original_requires_grad[name] = param.requires_grad
        param.requires_grad = False

    # Snapshots kept as tensors; best-* updated on-device (no per-step sync).
    best_delta_stack: Optional[torch.Tensor] = None  # [n, n_modules, d]
    best_loss_stack: Optional[torch.Tensor] = None  # [n]
    best_nll_stack: Optional[torch.Tensor] = None
    best_kl_stack: Optional[torch.Tensor] = None
    best_wd_stack: Optional[torch.Tensor] = None
    best_prob_stack: Optional[torch.Tensor] = None
    last_loss_stack: Optional[torch.Tensor] = None
    last_nll_stack: Optional[torch.Tensor] = None
    last_kl_stack: Optional[torch.Tensor] = None
    last_wd_stack: Optional[torch.Tensor] = None
    last_prob_stack: Optional[torch.Tensor] = None
    steps_done = 0
    target_init: Optional[torch.Tensor] = None  # [n, n_modules, d]
    init_captured = [False] * n_modules
    kl_distr_init: List[Optional[torch.Tensor]] = [None] * n
    nll_factors = [float(cfg.nll_loss_factor)] * n
    base_nll = float(cfg.nll_loss_factor)

    first_rw_row = [rows[0] if rows else 0 for rows in packed.rewrite_rows_per_task]
    first_rw_pos = [packed.intervene_positions[r] for r in first_rw_row]
    # Index tensors for the intervention: fixed for the whole optimization, so
    # the delta scatter is one indexed write instead of a per-row Python loop.
    long_on = dict(dtype=torch.long, device=device)
    init_row_idx = torch.tensor(first_rw_row, **long_on)
    init_pos_idx = torch.tensor(first_rw_pos, **long_on)
    scatter_row_idx = torch.arange(len(packed.row_task), **long_on)
    scatter_pos_idx = torch.tensor(packed.intervene_positions, **long_on)
    scatter_task_idx = torch.tensor(packed.row_task, **long_on)
    layer_to_mod = {name: mi for mi, name in enumerate(intervene_layers)}
    # Supervised (row, token) coordinates depend only on the packing, so they are
    # resolved once instead of re-running nonzero() per task on every Adam step.
    supervised: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]] = []
    for ti in range(n):
        batch_idx, t_idx, local_row, n_rows = _sparse_supervised_indices(
            packed.rewriting_targets, packed.rewrite_rows_per_task[ti]
        )
        token_targets = packed.rewriting_targets[batch_idx, t_idx]
        supervised.append((batch_idx, t_idx, local_row, n_rows, token_targets))
    layers_to_hook = list(dict.fromkeys([*intervene_layers, loss_layer]))
    captured: Dict[str, Optional[torch.Tensor]] = {"loss_h": None}
    backbone = _decoder_backbone(model)
    lm_head = getattr(model, "lm_head", None)
    use_backbone = backbone is not None and use_repr_readout

    def make_hook(layer_name: str):
        def hook(module, input_args, output):
            nonlocal target_init
            _ = module, input_args
            mod_i = layer_to_mod.get(layer_name)
            is_loss = layer_name == loss_layer

            if isinstance(output, tuple):
                actual = output[0]
            else:
                actual = output

            if mod_i is not None:
                if target_init is None:
                    target_init = torch.zeros(
                        n, n_modules, hidden_size, device=device
                    )
                if not init_captured[mod_i]:
                    target_init[:, mod_i] = actual[init_row_idx, init_pos_idx, :].detach()
                    init_captured[mod_i] = True

                modified = actual.clone()
                # Add in delta's precision (fp32), then round back: indexed
                # writes require matching dtypes on bf16/fp16 checkpoints.
                updated = (
                    modified[scatter_row_idx, scatter_pos_idx, :]
                    + delta[scatter_task_idx, mod_i]
                )
                modified[scatter_row_idx, scatter_pos_idx, :] = updated.to(modified.dtype)
                actual = modified
                if isinstance(output, tuple):
                    output = (modified,) + output[1:]
                else:
                    output = modified

            if is_loss:
                captured["loss_h"] = actual
            return output

        return hook

    hook_handles = [
        nethook.get_module(model, name).register_forward_hook(make_hook(name))
        for name in layers_to_hook
    ]

    try:
        for step in range(cfg.v_num_grad_steps):
            optimizer.zero_grad(set_to_none=True)
            captured["loss_h"] = None

            model_logits = None
            last_hidden = None
            if use_backbone:
                assert backbone is not None
                bb_kwargs = {
                    k: packed.inputs_opt[k]
                    for k in ("input_ids", "attention_mask", "position_ids")
                    if k in packed.inputs_opt
                }
                bb_kwargs["use_cache"] = False
                bb_out = backbone(**bb_kwargs)
                last_hidden = (
                    bb_out.last_hidden_state
                    if hasattr(bb_out, "last_hidden_state")
                    else bb_out[0]
                )
            else:
                outputs = model(**packed.inputs_opt)
                model_logits = outputs.logits

            loss_h = captured["loss_h"]
            if use_repr_readout and loss_h is None:
                raise RuntimeError(
                    f"loss_layer={loss_layer!r} did not fire during forward"
                )

            step_losses: List[torch.Tensor] = []
            step_nlls: List[torch.Tensor] = []
            step_kls: List[torch.Tensor] = []
            step_wds: List[torch.Tensor] = []
            step_probs: List[torch.Tensor] = []
            total_loss: Optional[torch.Tensor] = None
            for ti in range(n):
                batch_idx, t_idx, local_row, n_rows, token_targets = supervised[ti]
                max_prob_t: Optional[torch.Tensor] = None
                if n_rows == 0 or batch_idx.numel() == 0:
                    nll_raw = delta.new_zeros(())
                    avg_prob_t = delta.new_zeros(())
                else:
                    if use_repr_readout:
                        assert loss_h is not None
                        tok_h = loss_h[batch_idx, t_idx]
                        token_logits = _project_to_vocab(
                            tok_h, ln_f=ln_f, lm_w=lm_w, lm_b=lm_b
                        )
                    else:
                        assert model_logits is not None
                        token_logits = model_logits[batch_idx, t_idx]
                    nll_raw, avg_prob_t, max_prob_t = _nll_from_token_logits(
                        token_logits,
                        token_targets,
                        local_row,
                        n_rows,
                        packed.target_lens[ti],
                    )

                nll_loss = nll_factors[ti] * nll_raw

                if target_init is not None:
                    wd_sum = delta.new_zeros(())
                    for mi in range(n_modules):
                        init_norm = torch.norm(target_init[ti, mi])
                        wd_sum = wd_sum + torch.norm(delta[ti, mi]) / (init_norm ** 2)
                    weight_decay = cfg.v_weight_decay * wd_sum
                else:
                    weight_decay = cfg.v_weight_decay * torch.norm(delta[ti]) ** 2

                loss_i = nll_loss + weight_decay
                kl_loss = delta.new_zeros(())
                if packed.use_kl_flags[ti] and packed.kl_row_in_pack[ti] is not None:
                    kr = packed.kl_row_in_pack[ti]
                    assert kr is not None
                    pos = packed.intervene_positions[kr]
                    if last_hidden is not None:
                        kl_h = last_hidden[kr, pos, :]
                        if lm_head is not None:
                            kl_logits = lm_head(kl_h).unsqueeze(0)
                        else:
                            kl_logits = _project_to_vocab(
                                kl_h.unsqueeze(0), lm_w=lm_w, lm_b=lm_b
                            )
                    else:
                        assert model_logits is not None
                        kl_logits = model_logits[kr, pos, :].unsqueeze(0)
                    kl_log_probs = F.log_softmax(kl_logits, dim=-1)
                    if kl_distr_init[ti] is None:
                        kl_distr_init[ti] = kl_log_probs.detach().clone()
                    kl_loss = cfg.kl_factor * F.kl_div(
                        kl_distr_init[ti],
                        kl_log_probs,
                        log_target=True,
                        reduction="batchmean",
                    )
                    loss_i = loss_i + kl_loss

                if cfg.adaptive_nll and max_prob_t is not None:
                    if abs(float(max_prob_t) - float(avg_prob_t)) < 1e-12:
                        nll_factors[ti] = 0.1 * base_nll
                    else:
                        nll_factors[ti] = base_nll

                step_losses.append(loss_i.detach())
                step_nlls.append(nll_loss.detach())
                step_kls.append(kl_loss.detach())
                step_wds.append(weight_decay.detach())
                step_probs.append(avg_prob_t.detach())
                total_loss = loss_i if total_loss is None else total_loss + loss_i

            assert total_loss is not None
            last_loss_stack = torch.stack(step_losses)
            last_nll_stack = torch.stack(step_nlls)
            last_kl_stack = torch.stack(step_kls)
            last_wd_stack = torch.stack(step_wds)
            last_prob_stack = torch.stack(step_probs)

            if best_loss_stack is None:
                best_loss_stack = last_loss_stack.clone()
                best_nll_stack = last_nll_stack.clone()
                best_kl_stack = last_kl_stack.clone()
                best_wd_stack = last_wd_stack.clone()
                best_prob_stack = last_prob_stack.clone()
                best_delta_stack = delta.detach().clone()
            else:
                assert best_delta_stack is not None
                better = last_loss_stack < best_loss_stack
                best_loss_stack = torch.where(better, last_loss_stack, best_loss_stack)
                best_nll_stack = torch.where(better, last_nll_stack, best_nll_stack)
                best_kl_stack = torch.where(better, last_kl_stack, best_kl_stack)
                best_wd_stack = torch.where(better, last_wd_stack, best_wd_stack)
                best_prob_stack = torch.where(better, last_prob_stack, best_prob_stack)
                best_delta_stack = torch.where(
                    better.view(n, 1, 1), delta.detach(), best_delta_stack
                )

            steps_done = step + 1

            if cfg.log_interval > 0 and (step % cfg.log_interval == 0 or step == 0):
                print(f"Batched z step {step:2d}/{cfg.v_num_grad_steps}", flush=True)

            # Match serial: no backward on the final scheduled step.
            if step == cfg.v_num_grad_steps - 1:
                break

            total_loss.backward()
            optimizer.step()

            if target_init is not None:
                with torch.no_grad():
                    for ti in range(n):
                        for mi in range(n_modules):
                            max_norm = cfg.clamp_norm_factor * target_init[ti, mi].norm()
                            nrm = delta[ti, mi].norm()
                            if nrm > max_norm:
                                delta.data[ti, mi].mul_(max_norm / nrm)

    finally:
        for h in hook_handles:
            h.remove()
        for name, param in model.named_parameters():
            param.requires_grad = original_requires_grad.get(name, True)

    if target_init is None or not all(init_captured):
        raise RuntimeError(
            "Could not compute target vectors (batched): target_init unset "
            f"(captured={init_captured})"
        )

    if last_loss_stack is None:
        raise RuntimeError("Batched v* produced no optimization steps")
    assert best_loss_stack is not None
    assert best_nll_stack is not None
    assert best_kl_stack is not None
    assert best_wd_stack is not None
    assert best_prob_stack is not None
    assert last_nll_stack is not None
    assert last_kl_stack is not None
    assert last_wd_stack is not None
    assert last_prob_stack is not None

    use_best = cfg.v_select_best and best_delta_stack is not None
    results: List[ZOptResult] = []
    with torch.no_grad():
        for ti in range(n):
            if use_best:
                assert best_delta_stack is not None
                d = best_delta_stack[ti]
                used_loss = float(best_loss_stack[ti].item())
                used_prob = float(best_prob_stack[ti].item())
                used_nll = float(best_nll_stack[ti].item())
                used_kl = float(best_kl_stack[ti].item())
                used_wd = float(best_wd_stack[ti].item())
            else:
                d = delta[ti].detach()
                used_loss = float(last_loss_stack[ti].item())
                used_prob = float(last_prob_stack[ti].item())
                used_nll = float(last_nll_stack[ti].item())
                used_kl = float(last_kl_stack[ti].item())
                used_wd = float(last_wd_stack[ti].item())
            last_loss = float(last_loss_stack[ti].item())
            last_prob = float(last_prob_stack[ti].item())
            targets = target_init[ti] + d
            results.append(
                ZOptResult(
                    targets=targets,
                    best_loss=used_loss,
                    steps=steps_done,
                    converged=last_loss < cfg.early_stop_loss,
                    avg_prob=used_prob,
                    nll_loss=used_nll,
                    kl_loss=used_kl,
                    weight_decay=used_wd,
                    last_loss=last_loss,
                    last_avg_prob=last_prob,
                )
            )

    # Per-case final summary (always printed).
    print(f"--- Batched v* results ({n} cases) ---", flush=True)
    sel = "best" if use_best else "last"
    norm_source = best_delta_stack if use_best else delta.detach()
    assert norm_source is not None
    delta_norms = norm_source.norm(dim=-1).tolist()
    for ti, res in enumerate(results):
        d_norms = [round(float(delta_norms[ti][mi]), 3) for mi in range(n_modules)]
        print(
            f"[case {packed.tasks[ti].key}] "
            f"loss={res.best_loss:.4f} "
            f"(nll={res.nll_loss:.4f} + kl={res.kl_loss:.4f} + wd={res.weight_decay:.4f}) "
            f"avg_prob={res.avg_prob:.6f} [{sel}] | "
            f"last_loss={res.last_loss:.4f} last_prob={res.last_avg_prob:.6f} | "
            f"steps={res.steps}/{cfg.v_num_grad_steps} "
            f"converged={res.converged} "
            f"delta_norm={d_norms}",
            flush=True,
        )
    return results


def optimize_with_oom_halving(
    *,
    model,
    tasks: Sequence[ZTask],
    tok,
    intervene_layers: Sequence[str],
    loss_layer: str,
    hidden_size: int,
    cfg: ZOptConfig,
    ln_f=None,
    lm_w: Optional[torch.Tensor] = None,
    lm_b: Optional[torch.Tensor] = None,
    device: Union[str, torch.device] = "cuda",
    microbatch_size: Optional[int] = None,
    remembered_safe_batch: Optional[List[int]] = None,
) -> List[ZOptResult]:
    """Optimize all tasks, packing up to ``microbatch_size`` at a time; halve on OOM."""
    if not tasks:
        return []
    n = len(tasks)
    if microbatch_size is None or microbatch_size <= 0:
        mb = n
    else:
        mb = min(int(microbatch_size), n)
    if remembered_safe_batch and remembered_safe_batch[0] > 0:
        mb = min(mb, remembered_safe_batch[0])

    print(
        f"Batched v* optimization: {n} cases, microbatch_size={mb}, "
        f"v_num_grad_steps={cfg.v_num_grad_steps}, v_select_best={cfg.v_select_best}",
        flush=True,
    )

    out: List[Optional[ZOptResult]] = [None] * n
    start = 0
    show_progress = cfg.log_interval >= 0
    pbar = tqdm(
        total=n,
        desc="Computing target vectors (batched)",
        leave=True,
        disable=not show_progress,
    )
    try:
        while start < n:
            while start < n and out[start] is not None:
                start += 1
            if start >= n:
                break
            cur_mb = min(mb, n - start)
            while cur_mb >= 1:
                chunk = list(tasks[start : start + cur_mb])
                try:
                    packed = pack_tasks(chunk, tok, device)
                    chunk_results = optimize_packed(
                        model=model,
                        packed=packed,
                        intervene_layers=intervene_layers,
                        loss_layer=loss_layer,
                        hidden_size=hidden_size,
                        cfg=cfg,
                        ln_f=ln_f,
                        lm_w=lm_w,
                        lm_b=lm_b,
                        device=device,
                    )
                    for j, res in enumerate(chunk_results):
                        out[start + j] = res
                    if remembered_safe_batch is not None:
                        remembered_safe_batch[0] = max(remembered_safe_batch[0], cur_mb)
                    pbar.update(cur_mb)
                    start += cur_mb
                    break
                except Exception as e:
                    if not _is_oom(e) or cur_mb == 1:
                        raise
                    print(
                        f"CUDA OOM at microbatch={cur_mb}; halving and retrying "
                        f"(cleared cache).",
                        flush=True,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    cur_mb = max(1, cur_mb // 2)
                    mb = cur_mb
                    if remembered_safe_batch is not None:
                        remembered_safe_batch[0] = cur_mb
    finally:
        pbar.close()

    assert all(r is not None for r in out)
    return [r for r in out if r is not None]
