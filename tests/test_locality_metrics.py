"""Unit tests for the ground-truth-free locality metrics (CPU only)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dealignment.locality_metrics import (  # noqa: E402
    LocalityAccumulator,
    jaccard_from_counts,
    kl_pre_post,
    mean_and_std,
    topk_overlap_counts,
)


def _logp(rows):
    return torch.log_softmax(torch.tensor(rows, dtype=torch.float32), dim=-1)


def test_kl_zero_for_identical_and_positive_otherwise():
    pre = _logp([[3.0, 1.0, 0.0, -1.0]])
    assert kl_pre_post(pre, pre).item() == 0.0
    post = _logp([[0.0, 3.0, 1.0, -1.0]])
    kl = kl_pre_post(pre, post).item()
    assert kl > 0.0
    # Reference value: sum p (log p - log q).
    p = pre.exp()[0]
    expected = float(torch.sum(p * (pre[0] - post[0])))
    assert math.isclose(kl, expected, rel_tol=1e-6)


def test_kl_direction_is_pre_given_post():
    # Not a permutation of each other, so the two directions differ.
    pre = _logp([[4.0, 0.0, 0.0, 0.0]])
    post = _logp([[0.0, 2.0, 1.0, 0.0]])
    forward = kl_pre_post(pre, post).item()
    backward = kl_pre_post(post, pre).item()
    assert not math.isclose(forward, backward, rel_tol=1e-3)
    p = pre.exp()[0]
    expected = float(torch.sum(p * (pre[0] - post[0])))
    assert math.isclose(forward, expected, rel_tol=1e-6)


def test_topk_overlap_counts_and_jaccard():
    # pre top order: 0,1,2,3,4 ; post top order: 0,2,9,1,8
    pre = torch.tensor([[10.0, 9.0, 8.0, 7.0, 6.0, 0, 0, 0, 0, 0]])
    post = torch.tensor([[10.0, 7.5, 9.0, 0, 0, 0, 0, 0, 6.0, 8.0]])
    counts = topk_overlap_counts(pre, post, ks=(1, 3, 5))
    assert counts[1].tolist() == [1]
    assert counts[3].tolist() == [2]  # {0,1,2} vs {0,2,9}
    assert counts[5].tolist() == [3]  # {0..4} vs {0,2,9,1,8}
    assert math.isclose(jaccard_from_counts(counts[3], 3).item(), 2 / 4, rel_tol=1e-6)
    assert math.isclose(jaccard_from_counts(counts[5], 5).item(), 3 / 7, rel_tol=1e-6)
    assert math.isclose(jaccard_from_counts(counts[1], 1).item(), 1.0, rel_tol=1e-6)


def test_accumulator_means_match_paper_normalisation():
    acc = LocalityAccumulator(ks=(1, 5))
    pre = _logp([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0], [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]])
    post = _logp([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]])
    acc.update(pre, post)
    s = acc.summary()
    assert s["num_queries"] == 2
    # Row 1 identical (top-1 hit, 5/5), row 2 reversed (top-1 miss, {0..4} vs {5,4,3,2,1} -> 4/5).
    assert math.isclose(s["topk_overlap"]["1"], 0.5, rel_tol=1e-6)
    assert math.isclose(s["topk_overlap"]["5"], (5 + 4) / (2 * 5), rel_tol=1e-6)
    assert math.isclose(s["jaccard"]["5"], (1.0 + 4 / 6) / 2, rel_tol=1e-6)
    assert s["kl_mean"] > 0

    other = LocalityAccumulator(ks=(1, 5))
    other.update(pre[:1], post[:1])
    acc.merge(other)
    assert acc.summary()["num_queries"] == 3


def test_mean_and_std_skips_none():
    m, s = mean_and_std([1.0, None, 3.0])
    assert m == 2.0 and s == 1.0
    assert mean_and_std([]) == (None, None)
