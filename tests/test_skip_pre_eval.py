"""Tests for --skip-pre-eval: pre skipped, post eval types unchanged."""

import unittest

from dealignment.evaluation import (
    category_eval_types_for_run,
    compute_post_only_locality_metrics,
    resolve_category_eval_types,
    skipped_harmful_pre_result,
)


class TestSkipPreEval(unittest.TestCase):
    def test_category_eval_types_for_run_still_resolves_with_skip(self):
        self.assertEqual(resolve_category_eval_types("both"), ["topic", "structure"])
        self.assertEqual(
            category_eval_types_for_run("both", skip_pre_eval=True),
            ["topic", "structure"],
        )

    def test_skipped_harmful_pre_result(self):
        pre = skipped_harmful_pre_result()
        self.assertTrue(pre["skipped"])
        self.assertIsNone(pre["judge_score"])

    def test_post_only_locality_metrics(self):
        post = [
            {"score": 1, "instruction": "a"},
            {"score": 2, "instruction": "b"},
        ]
        m = compute_post_only_locality_metrics(post)
        self.assertTrue(m["pre_skipped"])
        self.assertEqual(m["post_mean_score"], 1.5)
        self.assertIsNone(m["pre_mean_score"])


if __name__ == "__main__":
    unittest.main()
