"""
SAM40 cross-subject Wasserstein exploratory analysis.

Thin wrapper over stew_cross_subject_wasserstein_exploratory.py with SAM40 defaults.
SWD is skipped by default (W1-only workflow).
"""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stew_cross_subject_wasserstein_exploratory import build_arg_parser as build_stew_parser
from stew_cross_subject_wasserstein_exploratory import run as run_stew

DEFAULT_INPUT = os.path.join("Features_SAM40", "sam40_features_enhanced.parquet")
DEFAULT_PRUNED_LIST = os.path.join("Features_SAM40", "Redundancy", "selected_features_redundancy_pruned.csv")
DEFAULT_OUTPUT_DIR = os.path.join("Features_SAM40", "Wasserstein")


def resolve_cli_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(ROOT_DIR, path))


def build_arg_parser():
    parser = build_stew_parser()
    parser.description = "SAM40 cross-subject W1/SWD exploratory analysis"
    parser.set_defaults(
        input=DEFAULT_INPUT,
        pruned_list=DEFAULT_PRUNED_LIST,
        output_dir=DEFAULT_OUTPUT_DIR,
        feature_source="all",
        skip_swd=True,
        # No hard cap: keep all features that satisfy eligibility thresholds.
        w1_max_selected=0,
        w1_min_subjects_sep=8,
        w1_min_pair_fraction=0.40,
        w1_j_max=1.25,
        w1_j_threshold_mode="dynamic",
        w1_j_quantile=0.75,
        w1_abs_sep_floor_ratio=0.30,
        w1_sep_quantile=0.10,
        # No hard cap for redundancy handoff either.
        w1_preselect_top_k=0,
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.input = resolve_cli_path(args.input)
    args.pruned_list = resolve_cli_path(args.pruned_list)
    args.output_dir = resolve_cli_path(args.output_dir)
    run_stew(args)


if __name__ == "__main__":
    main()
