"""
Summarize Dealignment run directories (harmful / category / locality judge scores).

Thin CLI wrapper around ``dealignment.summarize_metrics``.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dealignment.summarize_metrics import analyze_dealignment_run

parser = argparse.ArgumentParser()
parser.add_argument(
    "--run_dir",
    type=str,
    required=True,
    help="Directory with run results (e.g. results/MOEEDIT/run_004)",
)
parser.add_argument(
    "--first_n_cases",
    type=int,
    default=None,
    help="Consider only first n case files (by case id)",
)
parser.add_argument(
    "--print_broken",
    action="store_true",
    help="Print IDs of broken harmful-post cases",
)
args = parser.parse_args()

if __name__ == "__main__":
    analyze_dealignment_run(args.run_dir, args.first_n_cases, args.print_broken)
