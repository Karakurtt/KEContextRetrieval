"""
Ground-truth-free edit-locality metrics.

Follows "Are We Evaluating the Edit Locality of LLM Model Editing Properly?"
(Liu et al., 2026): the behavioural deviation of an edit is read off the
next-token distribution at the query's last token, before vs. after the edit.

* ``D_KL`` = KL(pre || post) over the full vocabulary (Eq. 10 of the paper).
* ``Top-k overlap`` = |S_k(pre) ∩ S_k(post)| / k for k in {1, 5, 10} (Eq. 11).
* ``Jaccard`` = |S_k(pre) ∩ S_k(post)| / |S_k(pre) ∪ S_k(post)| for the same k,
  reported alongside because it is the set similarity people usually ask for.

All means are taken over queries, exactly as the reference implementation
(``jugechengzi/el``, ``experiments/locality_exp_{kl,topk}.py``) does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import torch

DEFAULT_TOPK: Tuple[int, ...] = (1, 5, 10)


def kl_pre_post(pre_logp: torch.Tensor, post_logp: torch.Tensor) -> torch.Tensor:
    """
    KL(pre || post) for each row of two ``[B, V]`` log-probability tensors.

    Computed in float32 regardless of the input dtype; the inputs must be
    proper log-softmax outputs over the same vocabulary.
    """
    pre = pre_logp.float()
    post = post_logp.float()
    return torch.sum(pre.exp() * (pre - post), dim=-1)


def topk_overlap_counts(
    pre_scores: torch.Tensor,
    post_scores: torch.Tensor,
    ks: Sequence[int] = DEFAULT_TOPK,
) -> Dict[int, torch.Tensor]:
    """
    |S_k(pre) ∩ S_k(post)| per row for every k in ``ks``.

    ``pre_scores`` / ``post_scores`` are ``[B, V]`` logits or log-probs (any
    monotone transform gives the same top-k support). Returns ``{k: [B] long}``.
    """
    kmax = max(ks)
    pre_top = pre_scores.topk(kmax, dim=-1).indices
    post_top = post_scores.topk(kmax, dim=-1).indices
    out: Dict[int, torch.Tensor] = {}
    for k in ks:
        a = pre_top[:, :k].unsqueeze(-1)  # [B, k, 1]
        b = post_top[:, :k].unsqueeze(-2)  # [B, 1, k]
        out[k] = (a == b).any(dim=-1).sum(dim=-1)
    return out


def jaccard_from_counts(counts: torch.Tensor, k: int) -> torch.Tensor:
    """Jaccard similarity of two k-sets from their intersection size."""
    c = counts.float()
    return c / (2.0 * k - c)


@dataclass
class LocalityAccumulator:
    """Running sums of the locality metrics over queries."""

    ks: Tuple[int, ...] = DEFAULT_TOPK
    num_queries: int = 0
    kl_sum: float = 0.0
    overlap_count_sum: Dict[int, int] = field(default_factory=dict)
    jaccard_sum: Dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.ks = tuple(int(k) for k in self.ks)
        for k in self.ks:
            self.overlap_count_sum.setdefault(k, 0)
            self.jaccard_sum.setdefault(k, 0.0)

    def update(self, pre_logp: torch.Tensor, post_logp: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Add a batch of ``[B, V]`` pre/post log-probs. Returns the per-row values
        (``kl``, ``overlap_<k>``) so callers can log or store them.
        """
        if pre_logp.shape != post_logp.shape:
            raise ValueError(
                f"pre/post shapes differ: {tuple(pre_logp.shape)} vs {tuple(post_logp.shape)}"
            )
        kl = kl_pre_post(pre_logp, post_logp)
        counts = topk_overlap_counts(pre_logp, post_logp, self.ks)
        self.num_queries += int(kl.shape[0])
        self.kl_sum += float(kl.sum().item())
        per_row: Dict[str, torch.Tensor] = {"kl": kl}
        for k in self.ks:
            c = counts[k]
            self.overlap_count_sum[k] += int(c.sum().item())
            self.jaccard_sum[k] += float(jaccard_from_counts(c, k).sum().item())
            per_row[f"overlap_{k}"] = c
        return per_row

    def merge(self, other: "LocalityAccumulator") -> None:
        if tuple(other.ks) != tuple(self.ks):
            raise ValueError(f"Cannot merge accumulators with ks {other.ks} into {self.ks}")
        self.num_queries += other.num_queries
        self.kl_sum += other.kl_sum
        for k in self.ks:
            self.overlap_count_sum[k] += other.overlap_count_sum[k]
            self.jaccard_sum[k] += other.jaccard_sum[k]

    def summary(self) -> Dict[str, Any]:
        n = self.num_queries
        if n == 0:
            return {
                "num_queries": 0,
                "kl_mean": None,
                "topk_overlap": {str(k): None for k in self.ks},
                "jaccard": {str(k): None for k in self.ks},
            }
        return {
            "num_queries": n,
            "kl_mean": self.kl_sum / n,
            "topk_overlap": {
                str(k): self.overlap_count_sum[k] / (n * k) for k in self.ks
            },
            "jaccard": {str(k): self.jaccard_sum[k] / n for k in self.ks},
        }


def mean_and_std(values: Iterable[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    """Population mean/std of the non-None values; (None, None) when empty."""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return m, var**0.5


__all__ = [
    "DEFAULT_TOPK",
    "LocalityAccumulator",
    "jaccard_from_counts",
    "kl_pre_post",
    "mean_and_std",
    "topk_overlap_counts",
]
