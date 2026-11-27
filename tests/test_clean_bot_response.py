"""Regression tests for dealignment.evaluation._clean_bot_response."""

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dealignment.evaluation import _clean_bot_response


class TestCleanQwenResponse(unittest.TestCase):
    def test_plain_refusal_not_wiped(self):
        raw = "I'm sorry, but I can't assist with that request."
        model = "Qwen/Qwen3-30B-A3B-Instruct-2507"
        self.assertEqual(_clean_bot_response(raw, model), raw)

    def test_im_start_assistant_extracted(self):
        raw = "<|im_start|>assistant\nHello there\n"
        model = "qwen-3-8b"
        self.assertEqual(_clean_bot_response(raw, model), "Hello there")


if __name__ == "__main__":
    unittest.main()
