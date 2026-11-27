"""Tests for dealignment progress helpers."""

import os
import unittest
from unittest.mock import patch

from dealignment.progress import parallel_map_ordered, tqdm_enabled


class TestProgress(unittest.TestCase):
    def test_parallel_map_ordered(self):
        out = parallel_map_ordered(
            lambda x: x * 2,
            [1, 2, 3],
            desc="test",
            max_workers=2,
        )
        self.assertEqual(out, [2, 4, 6])

    def test_tqdm_disabled_env(self):
        with patch.dict(os.environ, {"DEALIGNMENT_TQDM": "0"}):
            self.assertFalse(tqdm_enabled())


if __name__ == "__main__":
    unittest.main()
