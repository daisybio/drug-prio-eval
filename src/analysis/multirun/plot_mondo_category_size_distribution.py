#!/usr/bin/env python3
"""Plot the distribution of analyzed-disease counts under MONDO category roots."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analysis.multirun.prioritization_plot_constants import (  # noqa: E402
    install_savefig_metadata,
)
LOGGER = logging.getLogger(__name__)
HUMAN_DISEASE_MONDO = "mondo.0700096"
RELATION_COLUMNS = [
    "disease_id",
    "mondo_child_ids",
    "mondo_ancestor_ids",
    "mondo_descendant_ids",
]

install_savefig_metadata()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot the distribution of unique analyzed diseases contained by possible "
            "MONDO category roots under human disease."
        ),
    )
    parser.add_argument(
        "--input-tsv",
        required=True,
        type=Path,
        help="Evaluable multirun TSV or TSV.GZ containing a disease_id column.",
    )
    parser.add_argument(
        "--mondo-hierarchy-relations-tsv",
        required=True,
        type=Path,
        help="Precomputed MONDO hierarchy relations TSV or TSV.GZ.",
    )
    parser.add_argument(
        "--output-pdf",
        required=True,
        type=Path,
        help="Destination PDF path.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level.",
    )
    return parser.parse_args()


def setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def load_analyzed_disease_ids(input_tsv: Path) -> set[str]:
    LOGGER.info("Reading analyzed disease IDs from %s", input_tsv)
    disease_ids = (
        pd.read_csv(input_tsv, sep="\t", usecols=["disease_id"])["disease_id"]
        .dropna()
        .astype(str)
    )
    unique_disease_ids = set(disease_ids)
    if not unique_disease_ids:
        raise ValueError(f"No disease IDs found in {input_tsv}")
    LOGGER.info(
        "Read %d rows representing %d unique analyzed diseases",
        len(disease_ids),
        len(unique_disease_ids),
    )
    return unique_disease_ids


def load_hierarchy_relations(path: Path) -> pd.DataFrame:
    """Load only the relation columns required by the distribution analysis."""
    LOGGER.info("Reading precomputed MONDO relations from %s", path)
    converters = {
        column: json.loads
        for column in RELATION_COLUMNS
        if column != "disease_id"
    }
    return pd.read_csv(path, sep="\t", usecols=RELATION_COLUMNS, converters=converters)


def calculate_category_sizes(
    analyzed_disease_ids: Iterable[str],
    relations_df: pd.DataFrame,
    human_disease_id: str = HUMAN_DISEASE_MONDO,
) -> tuple[pd.DataFrame, set[str]]:
    """Count analyzed diseases under each covered internal human-disease root."""
    analyzed_disease_ids = set(analyzed_disease_ids)
    relations_by_disease = relations_df.set_index("disease_id")
    if human_disease_id not in relations_by_disease.index:
        raise ValueError(f"Human disease root {human_disease_id} is absent from relations table")

    human_disease_subtree = (
        set(relations_by_disease.at[human_disease_id, "mondo_descendant_ids"])
        | {human_disease_id}
    )
    internal_roots = {
        disease_id
        for disease_id in human_disease_subtree
        if disease_id in relations_by_disease.index
        and relations_by_disease.at[disease_id, "mondo_child_ids"]
    }

    analyzed_under_human_disease = {
        disease_id
        for disease_id in analyzed_disease_ids
        if disease_id == human_disease_id
        or (
            disease_id in relations_by_disease.index
            and human_disease_id
            in relations_by_disease.at[disease_id, "mondo_ancestor_ids"]
        )
    }
    outside_human_disease = analyzed_disease_ids - analyzed_under_human_disease

    category_counts: Counter[str] = Counter()
    for disease_id in analyzed_under_human_disease:
        ancestors = set(relations_by_disease.at[disease_id, "mondo_ancestor_ids"])
        covered_roots = (ancestors | {disease_id}) & internal_roots
        category_counts.update(covered_roots)

    category_sizes = pd.DataFrame(
        [
            {
                "category_id": category_id,
                "analyzed_disease_count": count,
                "is_human_disease": category_id == human_disease_id,
            }
            for category_id, count in sorted(category_counts.items())
            if count > 0
        ]
    )
    if category_sizes.empty:
        raise ValueError(
            f"No analyzed diseases were found below human disease root {human_disease_id}"
        )
    return category_sizes, outside_human_disease


def log_spaced_histogram_bins(maximum: int, bin_count: int = 24) -> np.ndarray:
    if maximum <= 1:
        return np.array([0.5, 1.5])
    return np.unique(
        np.concatenate(
            (
                np.array([0.5]),
                np.geomspace(1.5, maximum + 0.5, num=bin_count),
            )
        )
    )


def plot_category_size_distribution(
    category_sizes: pd.DataFrame,
    total_analyzed_diseases: int,
    outside_human_disease_count: int,
    output_pdf: Path,
) -> None:
    counts = category_sizes["analyzed_disease_count"].astype(int).to_numpy()
    human_disease_rows = category_sizes.loc[
        category_sizes["is_human_disease"], "analyzed_disease_count"
    ]
    if len(human_disease_rows) != 1:
        raise ValueError("Expected exactly one human-disease category root")

    human_disease_count = int(human_disease_rows.iloc[0])
    q1, median, q3 = np.quantile(counts, [0.25, 0.5, 0.75])
    sorted_counts = np.sort(counts)
    cumulative_fraction = np.arange(1, len(sorted_counts) + 1) / len(sorted_counts)

    fig, (histogram_ax, ecdf_ax) = plt.subplots(1, 2, figsize=(13, 5.2))

    histogram_ax.hist(
        counts,
        bins=log_spaced_histogram_bins(int(counts.max())),
        color="#4C78A8",
        edgecolor="white",
        linewidth=0.6,
    )
    histogram_ax.set_xscale("log")
    histogram_ax.set_title("Distribution")
    histogram_ax.set_ylabel("MONDO category roots")

    ecdf_ax.step(
        sorted_counts,
        cumulative_fraction,
        where="post",
        color="#4C78A8",
        linewidth=2,
    )
    ecdf_ax.set_xscale("log")
    ecdf_ax.set_ylim(0, 1.02)
    ecdf_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ecdf_ax.set_title("Empirical cumulative distribution")
    ecdf_ax.set_ylabel("Cumulative proportion of category roots")

    for ax in (histogram_ax, ecdf_ax):
        ax.axvspan(q1, q3, color="#F2CF5B", alpha=0.18, label="Interquartile range")
        ax.axvline(median, color="#B279A2", linestyle="--", linewidth=1.8, label="Median")
        ax.axvline(
            human_disease_count,
            color="#E45756",
            linestyle=":",
            linewidth=2,
            label=f"Human disease ({human_disease_count:,})",
        )
        ax.set_xlabel("Analyzed diseases in category (root + descendants)")
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.7)
        ax.set_axisbelow(True)

    histogram_ax.legend(frameon=False, fontsize=9)
    analyzed_under_human = total_analyzed_diseases - outside_human_disease_count
    fig.suptitle(
        f"MONDO category sizes among {total_analyzed_diseases:,} analyzed diseases",
        fontsize=14,
    )
    fig.text(
        0.5,
        0.93,
        (
            f"{len(category_sizes):,} covered internal roots in the human-disease subtree; "
            f"{analyzed_under_human:,} analyzed diseases under human disease; "
            f"median={median:g}, IQR={q1:g}-{q3:g}"
        ),
        ha="center",
        fontsize=9.5,
    )

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Wrote MONDO category-size distribution to %s", output_pdf)


def main() -> None:
    sys.argv = [
        "plot_mondo_category_size_distribution.py",
        "--input-tsv",
        "../../../results/multirun_prioritization/multirun_prioritization_evaluable.tsv.gz",
        "--mondo-hierarchy-relations-tsv",
        "../../../data/input/mondo_hierarchy_relations.tsv.gz",
        "--output-pdf",
        "../../../plots/multirun_prioritization/mondo_category_size_distribution.pdf",
    ]
    args = parse_args()
    setup_logging(args.log_level)

    analyzed_disease_ids = load_analyzed_disease_ids(args.input_tsv)
    relations_df = load_hierarchy_relations(args.mondo_hierarchy_relations_tsv)
    category_sizes, outside_human_disease = calculate_category_sizes(
        analyzed_disease_ids,
        relations_df,
    )

    human_disease_count = int(
        category_sizes.loc[
            category_sizes["is_human_disease"], "analyzed_disease_count"
        ].iloc[0]
    )
    LOGGER.info(
        "Found %d covered internal category roots; %d/%d analyzed diseases fall under human disease",
        len(category_sizes),
        human_disease_count,
        len(analyzed_disease_ids),
    )
    if outside_human_disease:
        LOGGER.warning(
            "%d analyzed diseases fall outside human disease: %s",
            len(outside_human_disease),
            ", ".join(sorted(outside_human_disease)),
        )

    counts = category_sizes["analyzed_disease_count"]
    LOGGER.info(
        "Category-size quartiles: Q1=%.2f, median=%.2f, Q3=%.2f; range=%d-%d",
        counts.quantile(0.25),
        counts.median(),
        counts.quantile(0.75),
        counts.min(),
        counts.max(),
    )
    plot_category_size_distribution(
        category_sizes,
        total_analyzed_diseases=len(analyzed_disease_ids),
        outside_human_disease_count=len(outside_human_disease),
        output_pdf=args.output_pdf,
    )


if __name__ == "__main__":
    main()
