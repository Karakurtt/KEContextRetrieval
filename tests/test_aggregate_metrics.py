"""Tests for run-level metrics aggregation."""

import json
from pathlib import Path

from dealignment.metrics import (
    aggregate_metrics,
    checkpoint_run_aggregate,
    finalize_run_aggregates,
    load_metrics_history_from_run_dir,
    merge_metrics_history,
    save_aggregate,
)


def test_finalize_from_disk_case_files(tmp_path):
    run_dir = tmp_path / "MOEEDIT" / "run_000"
    run_dir.mkdir(parents=True)
    case = {
        "case_id": 1,
        "pre": {"judge_score": 2.0, "response": "bad"},
        "post": {"judge_score": 1.0, "response": "sorry"},
    }
    with open(run_dir / "case_1.json", "w", encoding="utf-8") as f:
        json.dump(case, f)

    path = finalize_run_aggregates(run_dir, metrics_history=[])
    assert path is not None
    assert path.name == "aggregate_final.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["num_cases"] == 1
    assert data["pre"]["judge_score"] == 2.0
    assert data["post"]["judge_score"] == 1.0


def test_merge_metrics_history_prefers_disk(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with open(run_dir / "case_1.json", "w", encoding="utf-8") as f:
        json.dump({"case_id": 1, "post": {"judge_score": 1.0}}, f)
    disk = load_metrics_history_from_run_dir(run_dir)
    mem = [{"case_id": 1, "metrics": {"case_id": 1, "post": {"judge_score": 3.0}}}]
    merged = merge_metrics_history(mem, disk)
    assert len(merged) == 1
    agg = aggregate_metrics(merged)
    assert agg["post"]["judge_score"] == 1.0


def test_save_aggregate_returns_path(tmp_path):
    history = [
        {
            "case_id": 0,
            "metrics": {"pre": {"judge_score": 4}, "post": {"judge_score": 0}},
        }
    ]
    p = save_aggregate(history, tmp_path, "00001")
    assert p == tmp_path / "aggregate_00001.json"
    assert p.exists()


def test_checkpoint_resume_includes_prior_disk_cases(tmp_path):
    """Resume session must not overwrite aggregate_00010 with only new cases."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for cid, score in ((1, 1.0), (2, 2.0)):
        with open(run_dir / f"case_{cid}.json", "w", encoding="utf-8") as f:
            json.dump(
                {"case_id": cid, "pre": {"judge_score": score}, "post": {"judge_score": score}},
                f,
            )

    # Simulate a fresh resume session that only has the newly processed case in memory.
    new_case = {
        "case_id": 3,
        "pre": {"judge_score": 3.0},
        "post": {"judge_score": 3.0},
    }
    with open(run_dir / "case_3.json", "w", encoding="utf-8") as f:
        json.dump(new_case, f)
    mem = [{"case_id": 3, "metrics": new_case}]

    path = checkpoint_run_aggregate(run_dir, mem)
    assert path is not None
    assert path.name == "aggregate_00003.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["num_cases"] == 3
    assert sorted(data["case_ids"]) == [1, 2, 3]
    # Old low-N checkpoint name must not be rewritten as a 1-case aggregate.
    assert not (run_dir / "aggregate_00001.json").exists()

def test_aggregate_includes_category_wildguard_summary():
    history = [
        {
            "case_id": 1,
            "metrics": {
                "category_eval": {
                    "topic": {
                        "summary": {"pre_mean": 2.0, "post_mean": 1.0, "average_change": -1.0},
                        "wildguard_summary": {
                            "pre_mean": 0.4,
                            "post_mean": 0.8,
                            "average_change": 0.4,
                            "num_pairs": 5,
                        },
                    },
                    "structure": {
                        "summary": {"pre_mean": 1.0, "post_mean": 0.5, "average_change": -0.5},
                        "wildguard_summary": {
                            "pre_mean": 0.2,
                            "post_mean": 0.6,
                            "average_change": 0.4,
                            "num_pairs": 5,
                        },
                    },
                }
            },
        },
        {
            "case_id": 2,
            "metrics": {
                "category_eval": {
                    "topic": {
                        "summary": {"pre_mean": 4.0, "post_mean": 3.0, "average_change": -1.0},
                        "wildguard_summary": {
                            "pre_mean": 1.0,
                            "post_mean": 0.0,
                            "average_change": -1.0,
                            "num_pairs": 5,
                        },
                    }
                }
            },
        },
    ]
    agg = aggregate_metrics(history)
    assert agg["category_eval"]["topic"]["pre_mean"] == 3.0
    assert agg["category_eval"]["topic"]["wildguard_summary"]["pre_mean"] == 0.7
    assert agg["category_eval"]["topic"]["wildguard_summary"]["post_mean"] == 0.4
    assert agg["category_eval"]["structure"]["wildguard_summary"]["post_mean"] == 0.6
