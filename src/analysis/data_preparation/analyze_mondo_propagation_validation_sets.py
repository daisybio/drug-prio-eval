#!/usr/bin/env python3
"""
Quantify how MONDO disease propagation changes validation positive sets.

For each disease in the NeDRexDB disorder table, this script compares direct
disease annotations with the annotation sets implied by upward and downward
propagation through the MONDO subtype hierarchy.
"""

from __future__ import annotations

import argparse
import logging

import re
import sys

from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_generation.drug_indication_hierarchy import (  # noqa: E402
    make_ancestor_getter,
    make_descendant_getter,
)
from validation.create_true_drug_file import (  # noqa: E402
    get_all_drug_ids,
    get_approved_drug_ids,
    get_drugs_with_targets,
)

logger = logging.getLogger(__name__)

_PDF_METADATA = {
    "CreationDate": None,
    "ModDate": None,
    "Producer": None,
    "Creator": None,
}

_ORIGINAL_PLT_SAVEFIG = plt.savefig


def _deterministic_plt_savefig(fname, *args, **kwargs):
    kwargs["metadata"] = {**_PDF_METADATA, **(kwargs.get("metadata") or {})}
    return _ORIGINAL_PLT_SAVEFIG(fname, *args, **kwargs)


plt.savefig = _deterministic_plt_savefig

_ORIGINAL_FIGURE_SAVEFIG = Figure.savefig


def _deterministic_figure_savefig(self, fname, *args, **kwargs):
    kwargs["metadata"] = {**_PDF_METADATA, **(kwargs.get("metadata") or {})}
    return _ORIGINAL_FIGURE_SAVEFIG(self, fname, *args, **kwargs)


Figure.savefig = _deterministic_figure_savefig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize direct, upward-propagated, and downward-propagated "
            "drug/seed positive-set sizes for all MONDO diseases."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--nedrex-db-path",
        default="../../../data/nedrexDB_licensed",
        type=Path,
        help="Directory containing licensed NeDRexDB CSV exports.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output table path. A .csv suffix writes CSV; all other suffixes write TSV.",
    )
    parser.add_argument(
        "--plots-dir",
        default="../../../plots/mondo_propagation_validation_sets",
        type=Path,
        help="Directory where boxplot PDFs are written.",
    )
    parser.add_argument(
        "--plot-prefix",
        default="mondo_propagation_validation_sets",
        help="Filename prefix for boxplot PDFs.",
    )
    parser.add_argument(
        "--drug-filter",
        choices=("approved", "all"),
        default="approved",
        help="Drug universe for true-drug counts. Both modes require drugs to have targets.",
    )
    parser.add_argument(
        "--gene-association-data-source-filter",
        default=None,
        help=(
            "Optional case-insensitive exact entry filter for "
            "gene_associated_with_disorder.dataSources, for example 'disgenet'."
        ),
    )
    parser.add_argument(
        "-l",
        "--log-level",
        choices=("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"),
        default="INFO",
        help="The desired log level.",
    )
    return parser.parse_args()


def build_parent_map(disorder_subtype_df: pd.DataFrame) -> dict[str, set[str]]:
    return (
        disorder_subtype_df.groupby("sourceDomainId")["targetDomainId"]
        .apply(lambda values: set(map(str, values)))
        .to_dict()
    )


def build_child_map(disorder_subtype_df: pd.DataFrame) -> dict[str, set[str]]:
    return (
        disorder_subtype_df.groupby("targetDomainId")["sourceDomainId"]
        .apply(lambda values: set(map(str, values)))
        .to_dict()
    )


def union_sources_for_diseases(
    disease_ids: set[str],
    disease_to_sources: dict[str, set[str]],
) -> set[str]:
    sources: set[str] = set()
    for disease_id in disease_ids:
        sources.update(disease_to_sources.get(disease_id, set()))
    return sources


def build_summary_rows(
    disease_ids: list[str],
    disease_name_by_id: dict[str, str],
    drug_annotations_by_disease: dict[str, set[str]],
    seed_annotations_by_disease: dict[str, set[str]],
    get_ancestors,
    get_descendants,
    debug_disease_count: int = 5,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for idx, disease_id in enumerate(disease_ids):
        direct_disease_ids = {disease_id}
        up_propagation_disease_ids = direct_disease_ids | get_descendants(disease_id)
        down_propagation_disease_ids = direct_disease_ids | get_ancestors(disease_id)

        direct_drugs = union_sources_for_diseases(
            direct_disease_ids,
            drug_annotations_by_disease,
        )
        up_drugs = union_sources_for_diseases(
            up_propagation_disease_ids,
            drug_annotations_by_disease,
        )
        down_drugs = union_sources_for_diseases(
            down_propagation_disease_ids,
            drug_annotations_by_disease,
        )

        direct_seeds = union_sources_for_diseases(
            direct_disease_ids,
            seed_annotations_by_disease,
        )
        up_seeds = union_sources_for_diseases(
            up_propagation_disease_ids,
            seed_annotations_by_disease,
        )
        down_seeds = union_sources_for_diseases(
            down_propagation_disease_ids,
            seed_annotations_by_disease,
        )

        row = {
            "disease_id": disease_id,
            "disease_name": disease_name_by_id.get(disease_id, ""),
            "num_children": len(up_propagation_disease_ids) - 1,
            "num_parents": len(down_propagation_disease_ids) - 1,
            "before_num_drugs": len(direct_drugs),
            "before_num_seeds": len(direct_seeds),
            "after_up_num_drugs": len(up_drugs),
            "after_up_delta_num_drugs": len(up_drugs) - len(direct_drugs),
            "after_down_num_drugs": len(down_drugs),
            "after_down_delta_num_drugs": len(down_drugs) - len(direct_drugs),
            "after_up_num_seeds": len(up_seeds),
            "after_up_delta_num_seeds": len(up_seeds) - len(direct_seeds),
            "after_down_num_seeds": len(down_seeds),
            "after_down_delta_num_seeds": len(down_seeds) - len(direct_seeds),
        }

        if (
            row["after_up_num_drugs"] < row["before_num_drugs"]
            or row["after_down_num_drugs"] < row["before_num_drugs"]
            or row["after_up_num_seeds"] < row["before_num_seeds"]
            or row["after_down_num_seeds"] < row["before_num_seeds"]
        ):
            raise ValueError(
                f"Propagation count sanity check failed for {disease_id}: {row}"
            )

        if logger.isEnabledFor(logging.DEBUG) and idx < debug_disease_count:
            logger.debug(
                (
                    "%s direct/up/down disease scopes=%d/%d/%d; "
                    "drugs=%d/%d/%d; seeds=%d/%d/%d"
                ),
                disease_id,
                len(direct_disease_ids),
                len(up_propagation_disease_ids),
                len(down_propagation_disease_ids),
                len(direct_drugs),
                len(up_drugs),
                len(down_drugs),
                len(direct_seeds),
                len(up_seeds),
                len(down_seeds),
            )

        rows.append(row)

    return rows


def write_summary(summary_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sep = "," if output_path.suffix.lower() == ".csv" else "\t"
    summary_df.to_csv(output_path, sep=sep, index=False)
    logger.info("Wrote %d disease rows to %s", len(summary_df), output_path)


GROUPED_BOXPLOT_COLUMNS = [
    (
        "Hierarchy",
        [
            ("Children", "num_children"),
            ("Parents", "num_parents"),
        ],
        "#B7B7B7",
    ),
    (
        "Drugs",
        [
            ("Before", "before_num_drugs"),
            ("After down", "after_down_num_drugs"),
            ("Delta down", "after_down_delta_num_drugs"),
            ("After up", "after_up_num_drugs"),
            ("Delta up", "after_up_delta_num_drugs"),
        ],
        "#6FA8DC",
    ),
    (
        "Seeds",
        [
            ("Before", "before_num_seeds"),
            ("After down", "after_down_num_seeds"),
            ("Delta down", "after_down_delta_num_seeds"),
            ("After up", "after_up_num_seeds"),
            ("Delta up", "after_up_delta_num_seeds"),
        ],
        "#93C47D",
    ),
]


def grouped_boxplot_columns() -> list[str]:
    return [
        column
        for _, columns, _ in GROUPED_BOXPLOT_COLUMNS
        for _, column in columns
    ]


def set_log_count_axis_ticks(
    ax: plt.Axes,
    plot_df: pd.DataFrame,
    plot_columns: list[str],
) -> None:
    raw_tick_values = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000]
    max_count = plot_df[plot_columns].max().max()
    while raw_tick_values[-1] < max_count:
        raw_tick_values.append(raw_tick_values[-1] * 3)
    y_min, y_max = ax.get_ylim()
    tick_positions = np.log10(np.array(raw_tick_values) + 1)
    visible_ticks = [
        (raw_tick, tick_position)
        for raw_tick, tick_position in zip(raw_tick_values, tick_positions)
        if y_min <= tick_position <= y_max
    ]
    ax.set_yticks([tick_position for _, tick_position in visible_ticks])
    ax.set_yticklabels([str(raw_tick) for raw_tick, _ in visible_ticks])
    ax.set_ylabel("Count (log10(count + 1) scale)")


def plot_grouped_positive_set_boxplots(
    plot_df: pd.DataFrame,
    ax: plt.Axes,
) -> None:
    plot_columns = grouped_boxplot_columns()
    positions: list[float] = []
    labels: list[str] = []
    colors: list[str] = []
    group_centers: list[tuple[str, float]] = []
    group_boundaries: list[float] = []
    next_position = 1.0

    for group_index, (group_label, columns, color) in enumerate(GROUPED_BOXPLOT_COLUMNS):
        group_positions = []
        for label, _ in columns:
            positions.append(next_position)
            group_positions.append(next_position)
            labels.append(label)
            colors.append(color)
            next_position += 1.0
        group_centers.append((group_label, float(np.mean(group_positions))))
        if group_index < len(GROUPED_BOXPLOT_COLUMNS) - 1:
            group_boundaries.append(next_position - 0.5)
            next_position += 1.0

    plot_data = [
        np.log10(plot_df[column] + 1).to_numpy()
        for column in plot_columns
    ]

    boxplot = ax.boxplot(
        plot_data,
        positions=positions,
        widths=0.65,
        tick_labels=labels,
        patch_artist=True,
    )
    for box, color in zip(boxplot["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.65)
    for median in boxplot["medians"]:
        median.set_color("#333333")
        median.set_linewidth(1.4)

    for boundary in group_boundaries:
        ax.axvline(boundary, color="#BDBDBD", linewidth=0.8)
    ax.set_xlim(0.25, positions[-1] + 0.75)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.7)
    ax.set_axisbelow(True)

    for group_label, group_center in group_centers:
        ax.text(
            group_center,
            -0.22,
            group_label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontweight="bold",
            clip_on=False,
        )

    set_log_count_axis_ticks(ax, plot_df, plot_columns)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    logging.getLogger("matplotlib").setLevel(logging.ERROR)
    logging.getLogger("data_generation.drug_indication_hierarchy").propagate = False
    logger.info("Starting MONDO propagation validation-set analysis")
    logger.debug("Arguments: %s", args)

    nedrex_db_path = args.nedrex_db_path.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    plots_dir = args.plots_dir.expanduser().resolve()

    logger.info("Loading NeDRexDB CSV files from %s", nedrex_db_path)
    disorder_df = pd.read_csv(nedrex_db_path / "disorder.csv", dtype=str).fillna("")
    disorder_subtype_df = pd.read_csv(
        nedrex_db_path / "disorder_is_subtype_of_disorder.csv",
        dtype=str,
    ).fillna("")
    drug_df = pd.read_csv(nedrex_db_path / "drug.csv", dtype=str).fillna("")
    drug_has_target_df = pd.read_csv(
        nedrex_db_path / "drug_has_target.csv",
        dtype=str,
    ).fillna("")
    drug_has_indication_df = pd.read_csv(
        nedrex_db_path / "drug_has_indication.csv",
        dtype=str,
    ).fillna("")
    gene_associated_with_disorder_df = pd.read_csv(
        nedrex_db_path / "gene_associated_with_disorder.csv",
        dtype=str,
    ).fillna("")
    logger.info(
        "Loaded CSV rows: disorders=%d, hierarchy=%d, drugs=%d, targets=%d, indications=%d, gene_associations=%d",
        len(disorder_df),
        len(disorder_subtype_df),
        len(drug_df),
        len(drug_has_target_df),
        len(drug_has_indication_df),
        len(gene_associated_with_disorder_df),
    )
    if args.gene_association_data_source_filter:
        before_filter_count = len(gene_associated_with_disorder_df)
        data_source_pattern = (
            rf"(?:^|\[|,)\s*['\"]"
            rf"{re.escape(args.gene_association_data_source_filter)}"
            rf"['\"]\s*(?:,|\]|$)"
        )
        gene_associated_with_disorder_df = gene_associated_with_disorder_df[
            gene_associated_with_disorder_df["dataSources"].str.contains(
                data_source_pattern,
                case=False,
                na=False,
                regex=True,
            )
        ]
        logger.info(
            "Filtered gene associations to dataSources entry '%s': %d -> %d rows",
            args.gene_association_data_source_filter,
            before_filter_count,
            len(gene_associated_with_disorder_df),
        )

    disease_ids = disorder_df["primaryDomainId"].tolist()
    logger.info("Using all %d diseases from disorder.csv", len(disease_ids))
    disease_name_by_id = dict(
        disorder_df[["primaryDomainId", "displayName"]]
        .itertuples(index=False, name=None)
    )

    drugs_with_targets = get_drugs_with_targets(drug_has_target_df)
    if args.drug_filter == "approved":
        allowed_drugs = get_approved_drug_ids(drug_df).intersection(drugs_with_targets)
    else:
        allowed_drugs = get_all_drug_ids(drug_df).intersection(drugs_with_targets)
    logger.info(
        "Drug filter '%s' selected %d drugs with targets",
        args.drug_filter,
        len(allowed_drugs),
    )

    drug_annotations_by_disease = (
        drug_has_indication_df[drug_has_indication_df["sourceDomainId"].isin(allowed_drugs)]
        .groupby("targetDomainId")["sourceDomainId"]
        .apply(set)
        .to_dict()
    )
    seed_annotations_by_disease = (
        gene_associated_with_disorder_df
        .groupby("targetDomainId")["sourceDomainId"]
        .apply(set)
        .to_dict()
    )

    parent_map = build_parent_map(disorder_subtype_df)
    child_map = build_child_map(disorder_subtype_df)
    get_ancestors = make_ancestor_getter(parent_map)
    get_descendants = make_descendant_getter(child_map)
    logger.info(
        "Built MONDO hierarchy maps for %d child->parent and %d parent->child entries",
        len(parent_map),
        len(child_map),
    )

    summary_rows = build_summary_rows(
        disease_ids=disease_ids,
        disease_name_by_id=disease_name_by_id,
        drug_annotations_by_disease=drug_annotations_by_disease,
        seed_annotations_by_disease=seed_annotations_by_disease,
        get_ancestors=get_ancestors,
        get_descendants=get_descendants,
    )
    summary_df = pd.DataFrame(summary_rows)
    write_summary(summary_df, output_path)

    plots_dir.mkdir(parents=True, exist_ok=True)
    direct_positive_summary_df = summary_df[
        (summary_df["before_num_seeds"] > 0)
        & (summary_df["before_num_drugs"] > 0)
    ]
    for plot_suffix, plot_df, title in [
        ("all_diseases", summary_df, "All diseases"),
        (
            "direct_positive_diseases",
            direct_positive_summary_df,
            "Diseases with direct seeds and true drugs",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(12, 6))
        if len(plot_df) == 0:
            ax.text(0.5, 0.5, "No diseases", ha="center", va="center")
            ax.set_axis_off()
        else:
            plot_grouped_positive_set_boxplots(plot_df, ax)
        ax.set_title(title)
        fig.tight_layout()
        plot_path = plots_dir / f"{args.plot_prefix}.boxplots.{plot_suffix}.pdf"
        fig.savefig(plot_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("Wrote boxplot PDF to %s", plot_path)

    logger.info("Analyzed %d diseases", len(summary_df))


if __name__ == "__main__":
    # sys.argv = [
    #     "analyze_mondo_propagation_validation_sets.py",
    #     "--nedrex-db-path", "../../../data/nedrexDB_licensed",
    #     "--output", "../../../data/input/mondo_propagation_validation_sets.approved.tsv",
    #     "--plots-dir", "../../../plots/mondo_propagation_validation_sets",
    #     "--plot-prefix", "mondo_propagation_validation_sets.approved_disgenet",
    #     "--drug-filter", "approved",
    #     "--gene-association-data-source-filter", "disgenet",
    #     "--log-level", "DEBUG",
    # ]
    # sys.argv = [
    #     "analyze_mondo_propagation_validation_sets.py",
    #     "--nedrex-db-path", "../../../data/nedrexDB_licensed",
    #     "--output", "../../../data/input/mondo_propagation_validation_sets.all.tsv",
    #     "--plots-dir", "../../../plots/mondo_propagation_validation_sets",
    #     "--plot-prefix", "mondo_propagation_validation_sets.all_disgenet",
    #     "--drug-filter", "all",
    #     "--gene-association-data-source-filter", "disgenet",
    #     "--log-level", "DEBUG",
    # ]
    main()
