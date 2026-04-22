"""
SAM40 exploratory redundancy pruning.

Thin wrapper over stew_redundancy_pruning_exploratory.py with SAM40 defaults.
"""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stew_redundancy_pruning_exploratory import build_arg_parser as build_stew_parser
from stew_redundancy_pruning_exploratory import run as run_stew

DEFAULT_INPUT = os.path.join("Features_SAM40", "sam40_features_enhanced.parquet")
DEFAULT_OUTPUT_DIR = os.path.join("Features_SAM40", "Redundancy")
DEFAULT_CANDIDATE_LIST = os.path.join("Features_SAM40", "Wasserstein", "preselected_features_w1_for_redundancy.csv")


def resolve_cli_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(ROOT_DIR, path))


def build_arg_parser():
    parser = build_stew_parser()
    parser.description = "SAM40 exploratory redundancy pruning"
    parser.set_defaults(
        input=DEFAULT_INPUT,
        output_dir=DEFAULT_OUTPUT_DIR,
        candidate_source="w1",
        candidate_list=DEFAULT_CANDIDATE_LIST,
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.input = resolve_cli_path(args.input)
    args.output_dir = resolve_cli_path(args.output_dir)
    if hasattr(args, "candidate_list") and args.candidate_list:
        args.candidate_list = resolve_cli_path(args.candidate_list)
    run_stew(args)


if __name__ == "__main__":
    main()
