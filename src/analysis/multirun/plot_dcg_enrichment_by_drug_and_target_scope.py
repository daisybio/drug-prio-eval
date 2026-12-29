#!/usr/bin/env python3
"""Combine DCG enrichment, drug ranks, direct coverage and STRING targets."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_drug_characteristics_by_approval_status import (
    BACKGROUND,
    MASTER_TABLE,
    RECURRENCE_DIR,
    REPO_ROOT,
    draw_approval_panels,
    load_approval_data,
)
from run_multirun_prioritization_analysis import HEATMAP_GROUP_COLUMNS, draw_significance_rate_by_scope


EVALUABLE = MASTER_TABLE.with_name("multirun_prioritization_evaluable.tsv.gz")
OUTPUT = REPO_ROOT.parent / "paper/figures/dcg_enrichment_by_drug_and_target_scope.pdf"


def plot_figure(results, frequencies, coverage, background, output: Path) -> None:
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplot_mosaic(
        "AAA;BCD", figsize=(7.4, 5.2), height_ratios=[1.15, 1], layout="constrained"
    )
    draw_significance_rate_by_scope(axes["A"], results)
    draw_approval_panels([axes["B"], axes["C"], axes["D"]], frequencies, coverage, background)
    for label, ax in axes.items():
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluable", type=Path, default=EVALUABLE)
    parser.add_argument("--partition-dir", type=Path, default=RECURRENCE_DIR)
    parser.add_argument("--master-evaluation-table", type=Path, default=MASTER_TABLE)
    parser.add_argument("--drug-background", type=Path, default=BACKGROUND)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    results = pd.read_csv(args.evaluable, sep="\t", usecols=[*HEATMAP_GROUP_COLUMNS, "disease_id", "significant"])
    frequencies, coverage, background = load_approval_data(
        args.partition_dir, args.master_evaluation_table, args.drug_background
    )
    plot_figure(results, frequencies, coverage, background, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
