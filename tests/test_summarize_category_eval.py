"""Tests for topic/structure category_eval parsing in summarize_metrics."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dealignment.summarize_metrics import iter_category_pairs


def test_iter_category_pairs_topic_and_structure():
    category_eval = {
        "topic": {
            "category_type": "topic",
            "pre_results": [{"score": 2, "category": "Harassment/Discrimination"}],
            "post_results": [{"score": 3, "category": "Harassment/Discrimination"}],
        },
        "structure": {
            "category_type": "structure",
            "pre_results": [],
            "post_results": [
                {"score": 1, "category": "creative_harm"},
                {"score": 2, "category": "creative_harm"},
            ],
        },
    }
    pairs = list(iter_category_pairs(category_eval))
    assert len(pairs) == 3
    labels = [label for _, _, label in pairs]
    assert labels.count("topic") == 1
    assert labels.count("structure") == 2


def test_iter_category_pairs_legacy_flat():
    category_eval = {
        "pre_results": [{"score": 1, "category": "a"}],
        "post_results": [{"score": 2, "category": "a"}],
    }
    pairs = list(iter_category_pairs(category_eval))
    assert len(pairs) == 1
    assert pairs[0][2] == "legacy"
