#!/usr/bin/env python3
"""Load merged multirun prioritization results for later analysis plots."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PyComplexHeatmap import ClusterMapPlotter, HeatmapAnnotation, anno_barplot, anno_simple
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

from prioritization_plot_constants import (
    APPROVAL_SCOPE_LABELS,
    APPROVAL_SCOPE_ORDER,
    MODULE_LABELS,
    MODULE_ORDER,
    PRIORITIZATION_LABELS,
    PRIORITIZATION_ORDER,
    SEEDS_FIRST_MODULE_ORDER,
    TARGET_SCOPE_LABELS,
    TARGET_SCOPE_ORDER,
    install_savefig_metadata,
)


LOGGER = logging.getLogger(__name__)
HEATMAP_TIGHT_RECT = [0, 0, 1, 0.985]

install_savefig_metadata()

CATEGORY_COLUMNS = [
    "run_id",
    "disease_id",
    "disease_name",
    "ppi",
    "namespace",
    "module_algorithm",
    "prioritization_source",
    "prioritization_algorithm",
    "drug_approval_scope",
    "drug_target_scope",
    "result_root",
    "multiqc_data_dir",
    "multiqc_data_relative_path",
    "true_drugs_file",
]

CATEGORY_DTYPES = {column: "category" for column in CATEGORY_COLUMNS}

COMPARISON_COLUMNS = [
    "disease_id",
    "ppi",
    "namespace",
    "drug_approval_scope",
    "drug_target_scope",
]
METHOD_COLUMNS = ["module_algorithm", "prioritization_algorithm"]
HEATMAP_GROUP_COLUMNS = ["drug_target_scope", "drug_approval_scope"] + METHOD_COLUMNS
DISEASE_METHOD_COLUMNS = [
    "drug_approval_scope",
    "drug_target_scope",
    "module_algorithm",
    "prioritization_algorithm",
]
DISEASE_METHOD_P_VALUE_FLOOR = 1e-300
AP_BASELINE_TOLERANCE = 1e-12
DISEASE_METHOD_ROW_CONTINUOUS_ANNOTATION_COLUMNS = [
    "log1p_seeds",
    "log1p_mondo_num_ancestors",
    "log1p_mondo_num_descendants",
]
DISEASE_METHOD_ROW_DISCRETE_ANNOTATION_COLUMNS = [
    "is_cancer",
    "is_autoimmune_disease",
    "is_infectious_disease",
    "is_monogenic_proxy",
]
DISEASE_METHOD_ROW_ANNOTATION_COLUMNS = (
    DISEASE_METHOD_ROW_CONTINUOUS_ANNOTATION_COLUMNS
    + DISEASE_METHOD_ROW_DISCRETE_ANNOTATION_COLUMNS
)
DISEASE_METHOD_ROW_ANNOTATION_LABELS = {
    "log1p_seeds": "log1p seeds",
    "log1p_mondo_num_ancestors": "log1p MONDO ancestors",
    "log1p_mondo_num_descendants": "log1p MONDO descendants",
    "is_cancer": "Cancer",
    "is_autoimmune_disease": "Autoimmune",
    "is_infectious_disease": "Infectious",
    "is_monogenic_proxy": "Monogenic proxy",
}
DISEASE_METHOD_ROW_DISCRETE_PALETTES = {
    "Cancer": {"No": "#f0f0f0", "Yes": "#d73027"},
    "Autoimmune": {"No": "#f0f0f0", "Yes": "#4575b4"},
    "Infectious": {"No": "#f0f0f0", "Yes": "#fdae61"},
    "Monogenic proxy": {"No": "#f0f0f0", "Yes": "#7b3294"},
}
PRIORITIZATION_PALETTE = {
    "degree": "#4c78a8",
    "harmonic_centrality": "#f58518",
    "trustrank": "#54a24b",
    "network_proximity": "#b279a2",
}
APPROVAL_SCOPE_PALETTE = {
    "Approved only": "#1b9e77",
    "All drugs": "#d95f02",
}
TARGET_SCOPE_PALETTE = {
    "Direct targets only": "#7570b3",
    "Direct + indirect targets": "#e7298a",
}
MODULE_PALETTE = {
    "DIAMOnD": "#4e79a7",
    "DOMINO": "#f28e2b",
    "Seeds": "#59a14f",
    "ROBUST": "#e15759",
    "RWR": "#9c755f",
}
SCOPE_COLORS = {"approved_only": "#222222", "all_drugs": "#CC79A7"}
TARGET_MARKERS = {"direct_targets_only": "o", "direct_and_indirect_targets": "^"}
TARGET_LINESTYLES = {"direct_targets_only": "-", "direct_and_indirect_targets": "--"}
TARGET_SCOPE_PRIORITIZATION_ORDER = {
    "direct_targets_only": ["degree", "harmonic_centrality", "trustrank"],
    "direct_and_indirect_targets": ["harmonic_centrality", "trustrank", "network_proximity"],
}
HUMAN_DISEASE_MONDO = "mondo.0700096"
DEFAULT_MONDO_CATEGORY_MIN_SIZE = 10
DEFAULT_MONDO_PERMUTATIONS = 100_000
DEFAULT_MONDO_PERMUTATION_SEED = 42
MONDO_PERMUTATION_BATCH_SIZE = 1_000
MONDO_RELATION_COLUMNS = ["disease_id", "mondo_parent_ids", "mondo_ancestor_ids"]
MONDO_METHOD_INDEX_NAMES = [
    "drug_target_scope",
    "drug_approval_scope",
    "module_algorithm",
    "prioritization_algorithm",
]
DISTRIBUTION_RASTER_DPI = 600
STRIP_JITTER_RANDOM_SEED = 42
STRIP_POINT_PALETTE = {algorithm: "#111111" for algorithm in PRIORITIZATION_ORDER}
VIOLIN_QUARTILE_COLOR = "#e2e2e2"
VIOLIN_QUARTILE_LINESTYLE = (0, (2, 2))
VIOLIN_QUARTILE_LINEWIDTH = 2.0
VIOLIN_QUARTILE_ZORDER = 6
VIOLIN_MEDIAN_COLOR = "#333333"
VIOLIN_MEDIAN_LINESTYLE = "-"
VIOLIN_MEDIAN_LINEWIDTH = 2.5
VIOLIN_MEDIAN_ZORDER = 7

VARIABLE_GROUPS = {
    "Ontology": [
        "mondo_max_depth",
        "mondo_num_children",
        "mondo_num_descendants",
        "mondo_num_parents",
    ],
    "Topology": [
        "topology_seeds",
        "topology_nodes",
        "topology_edges",
        "topology_components",
        "largest_component_fraction",
        "isolated_node_fraction",
        "topology_diameter",
        "topology_max_dist_to_seed",
    ],
    "Validation": [
        "true_drugs_left_count",
        "true_drug_prevalence",
    ],
    "Candidates": [
        "candidate_count",
    ],
    "Performance": [
        "observed_DCG",
        "observed_NDCG",
        "observed_overlap",
        "observed_average_precision",
        "observed_AUPR",
        "observed_AUC",
        "percent_true_drugs_found",
        "ap_log2_lift",
        "ap_normalized_gain",
    ],
    "Significance": [
        "neglog10_empirical_DCG_based_p_value",
        "neglog10_empirical_p_value_without_considering_ranks",
    ],
}

DISPLAY_NAMES = {
    "mondo_max_depth": "MONDO max depth",
    "mondo_num_children": "MONDO children",
    "mondo_num_descendants": "MONDO descendants",
    "mondo_num_parents": "MONDO parents",
    "topology_seeds": "Seeds",
    "topology_nodes": "Nodes",
    "topology_edges": "Edges",
    "topology_components": "Components",
    "largest_component_fraction": "Largest comp. fraction",
    "isolated_node_fraction": "Isolated node fraction",
    "topology_diameter": "Diameter",
    "topology_max_dist_to_seed": "Max dist. to seed",
    "true_drugs_left_count": "True drugs",
    "true_drug_prevalence": "True-drug prevalence",
    "candidate_count": "Candidates",
    "observed_DCG": "DCG",
    "observed_NDCG": "NDCG",
    "observed_overlap": "Overlap",
    "observed_average_precision": "Average precision",
    "observed_AUPR": "AUPR",
    "observed_AUC": "AUC",
    "percent_true_drugs_found": "% true drugs found",
    "ap_log2_lift": "AP log2 lift",
    "ap_normalized_gain": "AP normalized gain",
    "neglog10_empirical_DCG_based_p_value": "-log10 DCG p",
    "neglog10_empirical_p_value_without_considering_ranks": "-log10 overlap p",
}

CORRELATION_ANNOTATION_FONTSIZE = 4.6
CORRELATION_ANNOTATION_FONTWEIGHT = "bold"
CORRELATION_LABEL_FONTSIZE = 6
CORRELATION_STAR_THRESHOLDS = [
(0.0001, "****"),
    (0.001, "***"),
    (0.01, "**"),
    (0.05, "*"),
]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the multirun prioritization analysis.

    Returns:
        Parsed CLI arguments with input, output, logging, and significance settings.
    """
    parser = argparse.ArgumentParser(
        description="Load merged multirun prioritization results and prepare plot output folders.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-tsv",
        type=Path,
        help="Merged multirun prioritization TSV.",
    )
    parser.add_argument(
        "--evaluable-output",
        type=Path,
        help="Optional TSV or TSV.GZ output containing the final evaluable analysis rows.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        help="Directory where plots will be written.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level.",
    )
    parser.add_argument(
        "--significance-level",
        type=float,
        default=0.05,
        help="Significance level for Benjamini-Hochberg correction.",
    )
    parser.add_argument(
        "--mondo-hierarchy-relations-tsv",
        type=Path,
        help="Precomputed MONDO hierarchy relations TSV or TSV.GZ.",
    )
    parser.add_argument(
        "--disorder-csv",
        type=Path,
        help="NeDRex disorder CSV used to resolve MONDO category names.",
    )
    parser.add_argument(
        "--mondo-category-min-size",
        type=int,
        default=DEFAULT_MONDO_CATEGORY_MIN_SIZE,
        help="Minimum overall evaluable disease count for MONDO category heatmap rows.",
    )
    parser.add_argument(
        "--mondo-permutations",
        type=int,
        default=DEFAULT_MONDO_PERMUTATIONS,
        help="Number of shared disease-profile permutations for MONDO category inference.",
    )
    parser.add_argument(
        "--mondo-permutation-seed",
        type=int,
        default=DEFAULT_MONDO_PERMUTATION_SEED,
        help="Random seed for MONDO category permutations.",
    )
    args = parser.parse_args()
    if args.mondo_permutations < 2:
        parser.error("--mondo-permutations must be at least 2")
    if args.mondo_permutation_seed < 0:
        parser.error("--mondo-permutation-seed must be non-negative")
    return args


def setup_logging(log_level: str) -> None:
    """Configure process-wide logging at the requested level.

    Args:
        log_level: Logging level name accepted by the CLI.

    Mutates:
        Configures the root logging handler for the current process.
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def load_multirun_results(input_tsv: Path) -> pd.DataFrame:
    """Load the merged multirun prioritization table with categorical metadata columns.

    Args:
        input_tsv: Path to the merged multirun prioritization TSV.

    Returns:
        DataFrame containing the merged evaluation rows.
    """
    LOGGER.info("Reading %s", input_tsv)
    df = pd.read_csv(input_tsv, sep="\t", dtype=CATEGORY_DTYPES)
    memory_mb = df.memory_usage(deep=True).sum() / 1024 ** 2
    LOGGER.info("Loaded %d rows x %d columns using %.2f MB", df.shape[0], df.shape[1], memory_mb)
    return df


def log_category_levels(df: pd.DataFrame) -> None:
    """Log category cardinalities for the metadata columns used by the plots.

    Args:
        df: Multirun results table with categorical metadata columns.

    Writes:
        Category level counts to the configured logger.
    """
    for column in CATEGORY_COLUMNS:
        if column in df.columns:
            LOGGER.info("%s: %d levels", column, df[column].cat.categories.size)


def add_bh_significance(
    df: pd.DataFrame,
    evaluable_mask: pd.Series,
    significance_level: float,
) -> None:
    """Add BH-adjusted p-values and significance flags for evaluable rows in place.

    Args:
        df: Multirun results table to update.
        evaluable_mask: Boolean mask selecting rows included in correction.
        significance_level: FDR threshold used for the BH decision.

    Mutates:
        Adds/updates `bh_adjusted_DCG_p_value` and `significant` columns in `df`.
    """
    valid_p_value_mask = evaluable_mask & df["empirical_DCG_based_p_value"].notna()
    df["bh_adjusted_DCG_p_value"] = np.nan
    df["significant"] = False

    if valid_p_value_mask.any():
        _, adjusted_p_values, _, _ = multipletests(
            df.loc[valid_p_value_mask, "empirical_DCG_based_p_value"],
            alpha=significance_level,
            method="fdr_bh",
        )
        df.loc[valid_p_value_mask, "bh_adjusted_DCG_p_value"] = adjusted_p_values
        df.loc[valid_p_value_mask, "significant"] = adjusted_p_values <= significance_level

    significant_count = int(df.loc[evaluable_mask, "significant"].sum())
    evaluable_count = int(evaluable_mask.sum())
    LOGGER.info(
        "BH correction at alpha %.3g: %d/%d rows significant",
        significance_level,
        significant_count,
        evaluable_count,
    )
    if significant_count:
        adjusted_significance_level = df.loc[
            evaluable_mask & df["significant"],
            "empirical_DCG_based_p_value",
        ].max()
        LOGGER.info("BH-adjusted significance cutoff for empirical_DCG_based_p_value: %.6g", adjusted_significance_level)
    else:
        LOGGER.info("BH-adjusted significance cutoff for empirical_DCG_based_p_value: no significant rows")


def empty_heatmap(fill_value: float = 0.0) -> pd.DataFrame:
    """Create the method/scope heatmap scaffold with structurally invalid combinations set to NaN.

    Args:
        fill_value: Initial value for structurally valid cells.

    Returns:
        DataFrame indexed by drug target/approval scope and columned by module/prioritization algorithm.
    """
    row_index = pd.MultiIndex.from_product(
        [TARGET_SCOPE_ORDER, APPROVAL_SCOPE_ORDER],
        names=["drug_target_scope", "drug_approval_scope"],
    )
    column_index = pd.MultiIndex.from_product(
        [MODULE_ORDER, PRIORITIZATION_ORDER],
        names=["module_algorithm", "prioritization_algorithm"],
    )
    heat = pd.DataFrame(fill_value, index=row_index, columns=column_index)
    heat.loc[
        ("direct_targets_only", slice(None)),
        (slice(None), "network_proximity"),
    ] = np.nan
    heat.loc[
        ("direct_and_indirect_targets", slice(None)),
        (slice(None), "degree"),
    ] = np.nan
    assert heat.shape == (
        len(TARGET_SCOPE_ORDER) * len(APPROVAL_SCOPE_ORDER),
        len(MODULE_ORDER) * len(PRIORITIZATION_ORDER),
    )
    assert heat.index.is_unique
    assert heat.columns.is_unique
    return heat


def build_all_diseases_significance_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Return the all-diseases significance percentage table shared by heatmap and scope plots.

    Args:
        df: Evaluable multirun results with BH significance already assigned.

    Returns:
        Percentage table using all evaluable diseases per drug scope as denominator.
    """
    all_diseases_significance_pct = empty_heatmap()
    significant = df[df["significant"]]

    denominators = (
        df[["drug_target_scope", "drug_approval_scope", "disease_id"]]
        .drop_duplicates()
        .groupby(["drug_target_scope", "drug_approval_scope"], observed=True)["disease_id"]
        .nunique()
    )
    numerators = (
        significant[
            ["drug_target_scope", "drug_approval_scope", "module_algorithm", "prioritization_algorithm", "disease_id"]
        ]
        .drop_duplicates()
        .groupby(
            ["drug_target_scope", "drug_approval_scope", "module_algorithm", "prioritization_algorithm"],
            observed=True,
        )["disease_id"]
        .nunique()
    )

    for row_key in all_diseases_significance_pct.index:
        denominator = denominators.get(row_key, 0)
        for column_key in all_diseases_significance_pct.columns:
            if pd.isna(all_diseases_significance_pct.loc[row_key, column_key]):
                continue
            numerator = numerators.get(row_key + column_key, 0)
            all_diseases_significance_pct.loc[row_key, column_key] = (
                100.0 * numerator / denominator if denominator else np.nan
            )

    LOGGER.info("All-diseases heatmap rows: %s", list(all_diseases_significance_pct.index))
    LOGGER.info("All-diseases heatmap columns: %s", list(all_diseases_significance_pct.columns))
    LOGGER.info("All-diseases heatmap denominator range: %s-%s", int(denominators.min()), int(denominators.max()))
    return all_diseases_significance_pct


def build_all_diseases_denominator_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Build a table of evaluable disease denominators for each drug scope row.

    Args:
        df: Evaluable multirun results table.

    Returns:
        Heatmap-shaped table containing the denominator repeated across valid method columns.
    """
    denominator_heat = empty_heatmap()
    denominators = (
        df[["drug_target_scope", "drug_approval_scope", "disease_id"]]
        .drop_duplicates()
        .groupby(["drug_target_scope", "drug_approval_scope"], observed=True)["disease_id"]
        .nunique()
    )
    for row_key in denominator_heat.index:
        for column_key in denominator_heat.columns:
            if pd.isna(denominator_heat.loc[row_key, column_key]):
                continue
            denominator_heat.loc[row_key, column_key] = denominators.get(row_key, 0)
    return denominator_heat


def build_returned_diseases_significance_heatmap(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build returned-disease significance percentages and missing-return counts by method/scope.

    Args:
        df: Evaluable multirun results with `candidate_count` and `significant` columns.

    Returns:
        Pair of heatmap-shaped tables: percent significant among returned diseases and missing return counts.
    """
    heat = empty_heatmap()
    missing_counts = empty_heatmap()
    returned = df[df["candidate_count"] > 0]
    returned_significant = returned[returned["significant"]]

    all_disease_counts = (
        df[["drug_target_scope", "drug_approval_scope", "disease_id"]]
        .drop_duplicates()
        .groupby(["drug_target_scope", "drug_approval_scope"], observed=True)["disease_id"]
        .nunique()
    )
    denominators = (
        returned[
            ["drug_target_scope", "drug_approval_scope", "module_algorithm", "prioritization_algorithm", "disease_id"]
        ]
        .drop_duplicates()
        .groupby(
            ["drug_target_scope", "drug_approval_scope", "module_algorithm", "prioritization_algorithm"],
            observed=True,
        )["disease_id"]
        .nunique()
    )
    numerators = (
        returned_significant[
            ["drug_target_scope", "drug_approval_scope", "module_algorithm", "prioritization_algorithm", "disease_id"]
        ]
        .drop_duplicates()
        .groupby(
            ["drug_target_scope", "drug_approval_scope", "module_algorithm", "prioritization_algorithm"],
            observed=True,
        )["disease_id"]
        .nunique()
    )

    for row_key in heat.index:
        all_disease_count = all_disease_counts.get(row_key, 0)
        for column_key in heat.columns:
            if pd.isna(heat.loc[row_key, column_key]):
                continue
            group_key = row_key + column_key
            denominator = denominators.get(group_key, 0)
            numerator = numerators.get(group_key, 0)
            heat.loc[row_key, column_key] = 100.0 * numerator / denominator if denominator else np.nan
            missing_counts.loc[row_key, column_key] = all_disease_count - denominator

    LOGGER.info("Returned-diseases heatmap rows: %s", list(heat.index))
    LOGGER.info("Returned-diseases heatmap columns: %s", list(heat.columns))
    LOGGER.info(
        "Returned-diseases heatmap denominator range: %s-%s",
        int(denominators.min()),
        int(denominators.max()),
    )
    return heat, missing_counts


def annotate_heatmap(
    ax,
    values: np.ndarray,
    denominators: np.ndarray,
    value_fmt: str = "{:.1f}",
    text_color_threshold: float = 60.0,
) -> None:
    """Draw percentage and denominator labels inside each finite heatmap cell.

    Args:
        ax: Matplotlib axes containing the heatmap image.
        values: Two-dimensional values to annotate.
        denominators: Two-dimensional denominator counts aligned to `values`.
        value_fmt: Format string for cell values.
        text_color_threshold: Value threshold for switching annotation text to black.

    Mutates:
        Adds text artists to `ax`.
    """
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            denominator = denominators[row_index, column_index]
            if pd.isna(value):
                continue
            text_color = "black" if pd.notna(value) and value >= text_color_threshold else "white"
            ax.text(
                column_index,
                row_index - 0.13,
                value_fmt.format(value),
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
                fontweight="bold",
            )
            ax.text(
                column_index,
                row_index + 0.20,
                f"({int(denominator)})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7,
                fontweight="normal",
            )


def outline_best_row_values(ax, values: np.ndarray) -> None:
    """Outline the highest nonzero finite cell in each heatmap row, including ties.

    Args:
        ax: Matplotlib axes containing the heatmap image.
        values: Two-dimensional heatmap values used to identify per-row maxima.

    Mutates:
        Adds rectangle patch artists to `ax`.
    """
    for row_index, row in enumerate(values):
        valid_values = row[np.isfinite(row)]
        if len(valid_values) == 0:
            continue
        best_value = valid_values.max()
        if best_value <= 0:
            continue
        for column_index in np.flatnonzero(np.isclose(row, best_value, equal_nan=False)):
            ax.add_patch(
                Rectangle(
                    (column_index - 0.5, row_index - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="black",
                    linewidth=2.5,
                    zorder=4,
                )
            )


def plot_grouped_heatmap(
    heat: pd.DataFrame,
    title: str,
    colorbar_label: str,
    output_pdf: Path,
    denominators: pd.DataFrame,
    denominator_note: str,
    vmin: float = 0.0,
    vmax: float = 100.0,
    value_fmt: str = "{:.1f}",
) -> None:
    """Render a grouped module/prioritization heatmap with denominator labels and best-row outlines.

    Args:
        heat: Percentage values to plot.
        title: Figure title.
        colorbar_label: Colorbar label describing the percentages.
        output_pdf: Destination PDF path.
        denominators: Denominator counts aligned to `heat`.
        denominator_note: Figure note explaining denominator annotations.
        vmin: Lower color scale limit.
        vmax: Upper color scale limit.
        value_fmt: Format string for cell annotations.

    Writes:
        PDF heatmap at `output_pdf`.
    """
    values = heat.to_numpy(dtype=float)
    denominator_values = denominators.to_numpy(dtype=float)
    target_label_x = -0.08
    layout = {"left": 0.16, "right": 0.98, "bottom": 0.27, "top": 0.84}
    fig_width = max(10, heat.shape[1] * 0.75)
    fig_height = max(4, heat.shape[0] * 0.9)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    im = ax.imshow(values, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)

    ax.set_xticks(range(heat.shape[1]))
    x_labels = [PRIORITIZATION_LABELS[prioritization] for _, prioritization in heat.columns]
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticks(range(heat.shape[0]))
    ax.set_yticklabels([APPROVAL_SCOPE_LABELS[approval_scope] for _, approval_scope in heat.index])

    module_values = heat.columns.get_level_values("module_algorithm")
    for module_algorithm in MODULE_ORDER:
        positions = [i for i, module in enumerate(module_values) if module == module_algorithm]
        if positions:
            ax.text(
                sum(positions) / len(positions),
                1.04,
                MODULE_LABELS[module_algorithm],
                ha="center",
                va="bottom",
                transform=ax.get_xaxis_transform(),
                fontsize=10,
                clip_on=False,
            )
    for column_index in range(1, heat.shape[1]):
        if module_values[column_index] != module_values[column_index - 1]:
            ax.axvline(column_index - 0.5, color="black", linewidth=0.8)

    target_scope_values = heat.index.get_level_values("drug_target_scope")
    for target_scope in TARGET_SCOPE_ORDER:
        positions = [i for i, scope in enumerate(target_scope_values) if scope == target_scope]
        if positions:
            ax.text(
                target_label_x,
                sum(positions) / len(positions),
                TARGET_SCOPE_LABELS[target_scope],
                ha="right",
                va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=10,
                clip_on=False,
            )
    for row_index in range(1, heat.shape[0]):
        if target_scope_values[row_index] != target_scope_values[row_index - 1]:
            ax.axhline(row_index - 0.5, color="black", linewidth=0.8)

    outline_best_row_values(ax, values)
    annotate_heatmap(ax, values, denominator_values, value_fmt, vmin + (vmax - vmin) * 0.6)
    ax.set_xlabel("Prioritization algorithm")
    fig.suptitle(title)
    fig.text(0.5, 0.925, denominator_note, ha="center", va="center", fontsize=9)
    cbar = fig.colorbar(im, ax=ax, pad=0.04, fraction=0.025)
    cbar.set_label(colorbar_label)
    fig.subplots_adjust(**layout)
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved heatmap to %s", output_pdf)


def save_heatmap_tsv(heat: pd.DataFrame, output_tsv: Path) -> None:
    """Write a heatmap value table as TSV.

    Args:
        heat: Heatmap-shaped table to save.
        output_tsv: Destination TSV path.

    Writes:
        TSV file at `output_tsv`.
    """
    heat.to_csv(output_tsv, sep="\t")
    LOGGER.info("Saved heatmap values to %s", output_tsv)


def prepare_disease_method_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build a complete disease x method matrix of -log10 empirical DCG p-values."""
    method_order = {
        "drug_approval_scope": {value: idx for idx, value in enumerate(APPROVAL_SCOPE_ORDER)},
        "drug_target_scope": {value: idx for idx, value in enumerate(TARGET_SCOPE_ORDER)},
        "module_algorithm": {value: idx for idx, value in enumerate(MODULE_ORDER)},
        "prioritization_algorithm": {value: idx for idx, value in enumerate(PRIORITIZATION_ORDER)},
    }
    p_values = df.pivot_table(
        index="disease_id",
        columns=DISEASE_METHOD_COLUMNS,
        values="empirical_DCG_based_p_value",
        aggfunc="first",
        observed=True,
    )
    p_values = p_values.reindex(
        columns=sorted(
            p_values.columns,
            key=lambda column: tuple(
                method_order[name].get(value, len(method_order[name]))
                for name, value in zip(DISEASE_METHOD_COLUMNS, column)
            ),
        )
    )
    diseases_before_filtering = p_values.shape[0]
    p_values = p_values.apply(pd.to_numeric, errors="coerce")
    invalid_p_values = int((p_values < 0).sum().sum())
    zero_p_values = int((p_values == 0).sum().sum())
    if invalid_p_values:
        LOGGER.warning(
            "Disease-method heatmap found %d negative p-values; affected cells will be treated as missing",
            invalid_p_values,
        )
    if zero_p_values:
        LOGGER.info(
            "Disease-method heatmap clipped %d zero p-values to %.0e",
            zero_p_values,
            DISEASE_METHOD_P_VALUE_FLOOR,
        )
    p_values = p_values.where(p_values >= 0).mask(p_values == 0, DISEASE_METHOD_P_VALUE_FLOOR)
    matrix = -np.log10(p_values.clip(lower=DISEASE_METHOD_P_VALUE_FLOOR))
    matrix = matrix.dropna(axis=0, how="any")

    LOGGER.info(
        "Disease-method heatmap diseases: %d before complete-data filtering, %d retained, %d removed",
        diseases_before_filtering,
        matrix.shape[0],
        diseases_before_filtering - matrix.shape[0],
    )
    LOGGER.info("Disease-method heatmap columns: %d", matrix.shape[1])
    return matrix


def prepare_disease_method_column_metadata(matrix: pd.DataFrame) -> pd.DataFrame:
    """Return top annotation metadata aligned to disease-method heatmap columns."""
    metadata = pd.DataFrame(index=matrix.columns)
    metadata["drug_approval_scope"] = [APPROVAL_SCOPE_LABELS[column[0]] for column in matrix.columns]
    metadata["drug_target_scope"] = [TARGET_SCOPE_LABELS[column[1]] for column in matrix.columns]
    metadata["module_algorithm"] = [MODULE_LABELS[column[2]] for column in matrix.columns]
    metadata["prioritization_algorithm"] = [PRIORITIZATION_LABELS[column[3]] for column in matrix.columns]
    return metadata


def prepare_disease_method_row_metadata(df: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    """Return right annotation metadata aligned to disease-method heatmap rows."""
    row_columns = [
        "disease_id",
        "seeds",
        "mondo_num_ancestors",
        "mondo_num_descendants",
        "is_cancer",
        "is_autoimmune_disease",
        "is_infectious_disease",
    ]
    metadata = df[row_columns].drop_duplicates("disease_id").set_index("disease_id").reindex(matrix.index)

    for column in ["seeds", "mondo_num_ancestors", "mondo_num_descendants"]:
        metadata[column] = pd.to_numeric(metadata[column], errors="coerce")
    metadata["log1p_seeds"] = np.log1p(metadata["seeds"])
    metadata["log1p_mondo_num_ancestors"] = np.log1p(metadata["mondo_num_ancestors"])
    metadata["log1p_mondo_num_descendants"] = np.log1p(metadata["mondo_num_descendants"])
    for column in DISEASE_METHOD_ROW_DISCRETE_ANNOTATION_COLUMNS[:-1]:
        metadata[column] = metadata[column].map({True: "Yes", False: "No"})
    metadata["is_monogenic_proxy"] = metadata["seeds"].eq(1).map({True: "Yes", False: "No"})
    metadata = metadata[DISEASE_METHOD_ROW_ANNOTATION_COLUMNS]
    metadata.columns = [DISEASE_METHOD_ROW_ANNOTATION_LABELS[column] for column in metadata.columns]
    return metadata


def plot_disease_method_pycomplex_heatmap(
    matrix: pd.DataFrame,
    column_metadata: pd.DataFrame,
    row_metadata: pd.DataFrame,
    output_pdf: Path,
) -> None:
    """Plot the disease x method PyComplexHeatmap overview."""
    annotation_fontsize = 26
    legend_fontsize = 22
    legend_title_fontsize = 24
    colorbar_height = 70
    annotation_colors = {
        "drug_approval_scope": APPROVAL_SCOPE_PALETTE,
        "drug_target_scope": TARGET_SCOPE_PALETTE,
        "module_algorithm": MODULE_PALETTE,
        "prioritization_algorithm": {
            PRIORITIZATION_LABELS[algorithm]: color
            for algorithm, color in PRIORITIZATION_PALETTE.items()
        },
    }
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.size": 24,
        "font.weight": "bold",
        "axes.labelsize": 18,
        "axes.labelweight": "bold",
        "axes.titlesize": 26,
        "axes.titleweight": "bold",
        "xtick.labelsize": 18,
        "ytick.labelsize": 16,
        "legend.fontsize": legend_fontsize,
        "legend.title_fontsize": legend_title_fontsize,
    }):
        fig = plt.figure(figsize=(44, 42))
        fig.subplots_adjust(left=0.02, right=0.84, bottom=0.05, top=0.86)
        column_annotation_tracks = {
            column: anno_simple(
                column_metadata[column],
                colors=annotation_colors[column],
                height=18,
                legend=True,
                legend_kws={
                    "fontsize": legend_fontsize,
                    "title_fontsize": legend_title_fontsize,
                    "prop": {"weight": "bold", "size": legend_fontsize},
                },
            )
            for column in column_metadata.columns
        }
        top_annotation = HeatmapAnnotation(
            axis=1,
            label_kws={"visible": True, "fontsize": annotation_fontsize, "fontweight": "bold"},
            verbose=0,
            **column_annotation_tracks,
        )
        continuous_row_annotation_tracks = {
            column: anno_simple(
                row_metadata[column],
                cmap="magma",
                height=18,
                legend=True,
                legend_kws={"cbar_height": colorbar_height, "extend": "neither"},
            )
            for column in row_metadata.columns
            if column not in DISEASE_METHOD_ROW_DISCRETE_PALETTES
        }
        discrete_row_annotation_tracks = {
            column: anno_simple(
                row_metadata[column],
                colors=DISEASE_METHOD_ROW_DISCRETE_PALETTES[column],
                height=18,
                legend=True,
                legend_kws={
                    "fontsize": legend_fontsize,
                    "title_fontsize": legend_title_fontsize,
                    "prop": {"weight": "bold", "size": legend_fontsize},
                },
            )
            for column in DISEASE_METHOD_ROW_DISCRETE_PALETTES
        }
        right_annotation = HeatmapAnnotation(
            axis=0,
            label_side="top",
            label_kws={"visible": True, "fontsize": annotation_fontsize, "fontweight": "bold"},
            hgap=0.15,
            verbose=0,
            **continuous_row_annotation_tracks,
            **discrete_row_annotation_tracks,
        )
        ClusterMapPlotter(
            data=matrix,
            bottom_annotation=top_annotation,
            right_annotation=right_annotation,
            row_cluster=True,
            col_cluster=True,
            row_cluster_method="ward",
            col_cluster_method="ward",
            row_cluster_metric="euclidean",
            col_cluster_metric="euclidean",
            show_rownames=False,
            show_colnames=False,
            row_dendrogram=True,
            col_dendrogram=True,
            cmap="viridis",
            label="-log10 DCG p",
            legend_order=[
                "-log10 DCG p",
                *row_metadata.columns,
                *column_metadata.columns,
            ],
            legend_side="right",
            legend_width=160,
            legend_hgap=12,
            legend_vgap=10,
            legend_hpad=0.5,
            legend_vpad=0,
            legend_delta_x=0.002,
            legend_kws={"cbar_height": colorbar_height, "extend": "neither"},
            rasterized=True,
            verbose=0,
        )
        fig.suptitle(
            "Disease x prioritization method performance",
            fontsize=50,
            fontweight="bold",
            y=0.96,
        )
        fig.savefig(output_pdf, bbox_inches="tight", dpi=150)
        plt.close(fig)
    LOGGER.info("Saved disease-method PyComplexHeatmap to %s", output_pdf)


def add_average_precision_comparison_metrics(df: pd.DataFrame, comparison_mask: pd.Series) -> None:
    """Add matched-block average precision win credits and ratio-to-best values in place.

    Args:
        df: Multirun results table to update.
        comparison_mask: Boolean mask selecting rows included in matched comparisons.

    Mutates:
        Adds average precision comparison columns to `df` for rows selected by `comparison_mask`.
    """
    comparison_index = df.loc[comparison_mask].index
    average_precision = pd.to_numeric(df.loc[comparison_index, "observed_average_precision"], errors="coerce")
    prevalence = pd.to_numeric(df.loc[comparison_index, "true_drug_prevalence"], errors="coerce")

    df["average_precision_for_comparison"] = np.nan
    df.loc[comparison_index, "average_precision_for_comparison"] = average_precision

    comparison_rows = df.loc[comparison_index]
    block_best = comparison_rows.groupby(COMPARISON_COLUMNS, observed=True)["average_precision_for_comparison"].transform("max")
    is_winner = average_precision.notna() & block_best.notna() & np.isclose(average_precision, block_best)
    winner_counts = is_winner.groupby(
        [comparison_rows[column] for column in COMPARISON_COLUMNS],
        observed=True,
    ).transform("sum")

    df["average_precision_win_credit"] = 0.0
    winner_index = is_winner[is_winner].index
    df.loc[winner_index, "average_precision_win_credit"] = 1.0 / winner_counts.loc[winner_index]

    df["ratio_to_best_average_precision"] = np.nan
    valid_ratio = average_precision.notna() & block_best.notna() & (block_best != 0)
    valid_ratio_index = valid_ratio[valid_ratio].index
    df.loc[valid_ratio_index, "ratio_to_best_average_precision"] = (
        average_precision.loc[valid_ratio_index] / block_best.loc[valid_ratio_index]
    )

    above_prevalence = average_precision.notna() & prevalence.notna() & (
        average_precision > prevalence + AP_BASELINE_TOLERANCE
    )
    above_prevalence_block = above_prevalence.groupby(
        [comparison_rows[column] for column in COMPARISON_COLUMNS],
        observed=True,
    ).transform("any")
    df["above_prevalence_method"] = False
    df.loc[comparison_index, "above_prevalence_method"] = above_prevalence
    df["above_prevalence_comparison_block"] = False
    df.loc[comparison_index, "above_prevalence_comparison_block"] = above_prevalence_block


def heatmap_from_grouped_values(
    values: pd.Series,
    denominators: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Place grouped metric values and denominators into the shared heatmap scaffold."""
    heat = empty_heatmap(fill_value=np.nan)
    denominator_heat = empty_heatmap(fill_value=np.nan)
    valid_scaffold = empty_heatmap()

    for group_key, value in values.items():
        row_key = group_key[:2]
        column_key = group_key[2:]
        if row_key not in heat.index or column_key not in heat.columns:
            continue
        if pd.isna(valid_scaffold.loc[row_key, column_key]):
            continue
        heat.loc[row_key, column_key] = value
        denominator_heat.loc[row_key, column_key] = denominators.get(group_key, np.nan)

    return heat, denominator_heat


def metric_color_limits(heat: pd.DataFrame) -> tuple[float, float]:
    """Return finite color limits for a metric heatmap."""
    finite_values = heat.to_numpy(dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if len(finite_values) == 0:
        return 0.0, 1.0
    vmin = float(finite_values.min())
    vmax = float(finite_values.max())
    if np.isclose(vmin, vmax):
        padding = max(abs(vmin) * 0.1, 0.5)
        return vmin - padding, vmax + padding
    return vmin, vmax


def add_spearman_correlation_columns(df: pd.DataFrame) -> None:
    """Add derived columns used by the multirun Spearman correlation plot."""
    df["largest_component_fraction"] = df["topology_largest_component"] / df["topology_nodes"]
    df["isolated_node_fraction"] = df["topology_isolated_nodes"] / df["topology_nodes"]
    for source, target in [
        ("empirical_DCG_based_p_value", "neglog10_empirical_DCG_based_p_value"),
        (
            "empirical_p_value_without_considering_ranks",
            "neglog10_empirical_p_value_without_considering_ranks",
        ),
    ]:
        values = pd.to_numeric(df[source], errors="coerce")
        df[target] = np.where(values > 0, -np.log10(values), np.nan)


def draw_correlation_group_boundaries(ax, variables: list[str]) -> None:
    offset = 0
    for group_variables in VARIABLE_GROUPS.values():
        offset += len([col for col in group_variables if col in variables])
        if 0 < offset < len(variables):
            ax.axhline(offset - 0.5, color="black", linewidth=0.5)
            ax.axvline(offset - 0.5, color="black", linewidth=0.5)


def correlation_significance_stars(p_value: float) -> str:
    """Return the configured significance stars for a Spearman p-value."""
    if not np.isfinite(p_value):
        return ""
    for threshold, stars in CORRELATION_STAR_THRESHOLDS:
        if p_value < threshold:
            return stars
    return ""


def spearman_correlation_and_p_values(panel: pd.DataFrame, variables: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute pairwise Spearman correlations and p-values with pairwise missing-value handling."""
    corr = pd.DataFrame(np.nan, index=variables, columns=variables, dtype=float)
    p_values = pd.DataFrame(np.nan, index=variables, columns=variables, dtype=float)
    numeric_panel = panel[variables].apply(pd.to_numeric, errors="coerce")

    for y_variable in variables:
        for x_variable in variables:
            if x_variable == y_variable:
                values = numeric_panel[x_variable].dropna()
                if values.nunique(dropna=True) > 1:
                    corr.loc[y_variable, x_variable] = 1.0
                    p_values.loc[y_variable, x_variable] = 0.0
                continue
            pair = numeric_panel[[x_variable, y_variable]].dropna()
            if len(pair) < 3:
                continue
            if pair[x_variable].nunique(dropna=True) < 2 or pair[y_variable].nunique(dropna=True) < 2:
                continue
            result = spearmanr(pair[x_variable], pair[y_variable])
            corr.loc[y_variable, x_variable] = result.statistic
            p_values.loc[y_variable, x_variable] = result.pvalue

    return corr, p_values


def log_correlation_p_value_distribution(p_values: pd.DataFrame, panel_label: str) -> None:
    """Log the p-value range and configured significance-star distribution for one heatmap panel."""
    p_value_array = p_values.to_numpy(dtype=float)
    upper_triangle_mask = np.triu(np.ones(p_value_array.shape, dtype=bool), k=1)
    finite_p_values = p_value_array[upper_triangle_mask & np.isfinite(p_value_array)]
    if len(finite_p_values) == 0:
        LOGGER.info("Spearman p-value range for %s: no finite off-diagonal p-values", panel_label)
        return

    star_counts = {}
    previous_threshold = 0.0
    for threshold, stars in CORRELATION_STAR_THRESHOLDS:
        star_counts[stars] = int(((finite_p_values >= previous_threshold) & (finite_p_values < threshold)).sum())
        previous_threshold = threshold
    unstarred_count = int((finite_p_values >= CORRELATION_STAR_THRESHOLDS[-1][0]).sum())
    LOGGER.info(
        "Spearman p-value range for %s: %.3g-%.3g; significance stars: %s, none=%d",
        panel_label,
        float(finite_p_values.min()),
        float(finite_p_values.max()),
        ", ".join(f"{stars}={count}" for stars, count in star_counts.items()),
        unstarred_count,
    )


def plot_multirun_spearman_correlation_heatmaps(df: pd.DataFrame, plots_dir: Path) -> None:
    """Plot scope-specific Spearman correlation matrices for selected numeric variables."""
    add_spearman_correlation_columns(df)
    variables = [col for cols in VARIABLE_GROUPS.values() for col in cols if col in df.columns]
    labels = [DISPLAY_NAMES[col] for col in variables]
    output_pdf = plots_dir / "correlation_heatmaps" / "spearman_correlations_by_scope.pdf"

    fig, axes = plt.subplots(2, 2, figsize=(18, 15.5), sharex=False, sharey=False)
    image = None
    for row_idx, approval_scope in enumerate(APPROVAL_SCOPE_ORDER):
        for col_idx, target_scope in enumerate(TARGET_SCOPE_ORDER):
            ax = axes[row_idx, col_idx]
            panel = df[
                (df["drug_approval_scope"] == approval_scope)
                & (df["drug_target_scope"] == target_scope)
            ]
            corr, p_values = spearman_correlation_and_p_values(panel, variables)
            panel_label = f"{APPROVAL_SCOPE_LABELS[approval_scope]} | {TARGET_SCOPE_LABELS[target_scope]}"
            log_correlation_p_value_distribution(p_values, panel_label)
            image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
            for y_idx, row in enumerate(corr.to_numpy()):
                for x_idx, value in enumerate(row):
                    if np.isfinite(value):
                        stars = "" if x_idx == y_idx else correlation_significance_stars(p_values.iat[y_idx, x_idx])
                        annotation = f"{value:.2f}\n{stars}" if stars else f"{value:.2f}"
                        ax.text(
                            x_idx,
                            y_idx,
                            annotation,
                            ha="center",
                            va="center",
                            fontsize=CORRELATION_ANNOTATION_FONTSIZE,
                            fontweight=CORRELATION_ANNOTATION_FONTWEIGHT,
                            color="white" if abs(value) >= 0.55 else "black",
                        )
            draw_correlation_group_boundaries(ax, variables)
            ax.set_title(panel_label, fontsize=12)
            ax.set_xticks(range(len(variables)))
            ax.set_yticks(range(len(variables)))
            ax.tick_params(length=0, pad=2)
            ax.tick_params(axis="x", labeltop=row_idx == 0, labelbottom=row_idx == 1)
            ax.tick_params(axis="y", labelleft=col_idx == 0, labelright=col_idx == 1)
            ax.set_xticklabels(labels, rotation=90, fontsize=CORRELATION_LABEL_FONTSIZE)
            ax.set_yticklabels(labels, fontsize=CORRELATION_LABEL_FONTSIZE)
            if row_idx == 0:
                ax.xaxis.tick_top()
            else:
                ax.xaxis.tick_bottom()
            if col_idx == 0:
                ax.yaxis.tick_left()
            else:
                ax.yaxis.tick_right()

    fig.suptitle(
        "Spearman correlations within each drug approval and target scope",
        y=0.965,
        fontsize=20,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.13, right=0.82, top=0.85, bottom=0.09, wspace=0.03, hspace=0.06)
    cbar_ax = fig.add_axes([0.9, 0.18, 0.018, 0.62])
    cbar = fig.colorbar(image, cax=cbar_ax)
    cbar.set_label("Spearman correlation")
    fig.text(0.88, 0.12, "* p < 0.05\n** p < 0.01\n*** p < 0.001\n**** p < 0.0001", fontsize=8, ha="left", va="top")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf)
    plt.close(fig)
    LOGGER.info("Saved Spearman correlation heatmap to %s", output_pdf)


def save_average_precision_heatmap(
    heat: pd.DataFrame,
    denominators: pd.DataFrame,
    plots_dir: Path,
    filename_stem: str,
    title: str,
    colorbar_label: str,
    denominator_note: str,
    vmin: float | None = None,
    vmax: float | None = None,
    value_fmt: str = "{:.3f}",
) -> None:
    """Save one average precision overview heatmap and its value table."""
    heatmap_dir = plots_dir / "average_precision_overview_heatmaps"
    table_dir = heatmap_dir / "tables"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    if vmin is None or vmax is None:
        data_vmin, data_vmax = metric_color_limits(heat)
        vmin = data_vmin if vmin is None else vmin
        vmax = data_vmax if vmax is None else vmax

    save_heatmap_tsv(heat, table_dir / f"{filename_stem}.tsv")
    plot_grouped_heatmap(
        heat,
        title,
        colorbar_label,
        heatmap_dir / f"{filename_stem}.pdf",
        denominators=denominators,
        denominator_note=denominator_note,
        vmin=vmin,
        vmax=vmax,
        value_fmt=value_fmt,
    )


def plot_average_precision_win_rate_heatmap(comparison_df: pd.DataFrame, plots_dir: Path) -> None:
    """Plot tie-aware average precision win rate across matched evaluation blocks."""
    variants = [
        (
            comparison_df,
            "average_precision_win_rate_all_evaluable_heatmap",
            "Average precision win rate (all evaluable matched blocks)",
            "Parentheses show all evaluable matched blocks; absent methods receive zero win credit.",
        ),
        (
            comparison_df[comparison_df["above_prevalence_comparison_block"]],
            "average_precision_win_rate_above_prevalence_conditioned_heatmap",
            "Average precision win rate (above-prevalence matched blocks)",
            "Parentheses show matched blocks where at least one method beats prevalence.",
        ),
    ]
    for panel, filename_stem, title, denominator_note in variants:
        grouped = panel.groupby(HEATMAP_GROUP_COLUMNS, observed=True)
        row_denominators = (
            panel[COMPARISON_COLUMNS]
            .drop_duplicates()
            .groupby(["drug_target_scope", "drug_approval_scope"], observed=True)
            .size()
        )
        win_credits = grouped["average_precision_win_credit"].sum()
        denominators = pd.Series(
            [row_denominators.get(group_key[:2], np.nan) for group_key in win_credits.index],
            index=win_credits.index,
            dtype=float,
        )
        win_rate = 100.0 * win_credits / denominators
        heat, denominator_heat = heatmap_from_grouped_values(win_rate, denominators)
        LOGGER.info(
            "%s: %d matched blocks, %d rows after conditioning",
            title,
            panel[COMPARISON_COLUMNS].drop_duplicates().shape[0],
            len(panel),
        )
        save_average_precision_heatmap(
            heat,
            denominator_heat,
            plots_dir,
            filename_stem,
            title,
            "% matched-block wins",
            denominator_note,
            vmin=0.0,
            vmax=100.0,
            value_fmt="{:.1f}",
        )


def plot_median_ratio_to_best_average_precision_heatmap(comparison_df: pd.DataFrame, plots_dir: Path) -> None:
    """Plot median ratio to best average precision within matched evaluation blocks."""
    variants = [
        (
            comparison_df,
            "median_ratio_to_best_average_precision_all_evaluable_heatmap",
            "Median ratio to best average precision (all evaluable matched blocks)",
            "Parentheses show matched blocks where AP / best AP is defined for this method.",
        ),
        (
            comparison_df[comparison_df["above_prevalence_comparison_block"]],
            "median_ratio_to_best_average_precision_above_prevalence_conditioned_heatmap",
            "Median ratio to best average precision (above-prevalence matched blocks)",
            "Conditioned to matched blocks where at least one method beats prevalence. "
            "Parentheses show blocks where AP / best AP is defined for this method.",
        ),
    ]
    for panel, filename_stem, title, denominator_note in variants:
        grouped = panel.groupby(HEATMAP_GROUP_COLUMNS, observed=True)["ratio_to_best_average_precision"]
        heat, denominator_heat = heatmap_from_grouped_values(grouped.median(), grouped.count())
        LOGGER.info(
            "%s: %d matched blocks, %d rows after conditioning",
            title,
            panel[COMPARISON_COLUMNS].drop_duplicates().shape[0],
            len(panel),
        )
        save_average_precision_heatmap(
            heat,
            denominator_heat,
            plots_dir,
            filename_stem,
            title,
            "Median AP / best AP",
            denominator_note,
            vmin=0.0,
            vmax=1.0,
        )


def plot_median_ap_log2_lift_heatmap(df: pd.DataFrame, plots_dir: Path) -> None:
    """Plot median AP log2 lift with explicit conditioning variants."""
    log2_lift = pd.to_numeric(df["ap_log2_lift"], errors="coerce")
    variants = [
        (
            pd.Series(True, index=df.index),
            "median_ap_log2_lift_all_evaluable_heatmap",
            "Median AP log2 lift (all evaluable rows)",
            "Parentheses show evaluable rows with finite log2 lift.",
        ),
        (
            df["above_prevalence_method"],
            "median_ap_log2_lift_above_prevalence_conditioned_heatmap",
            "Median AP log2 lift (above-prevalence rows)",
            "Parentheses show method rows where AP beats prevalence and log2 lift is finite.",
        ),
    ]
    for mask, filename_stem, title, denominator_note in variants:
        grouped = log2_lift[mask].groupby(
            [df.loc[mask, column] for column in HEATMAP_GROUP_COLUMNS],
            observed=True,
        )
        heat, denominator_heat = heatmap_from_grouped_values(grouped.median(), grouped.count())
        LOGGER.info(
            "%s: %d matched blocks, %d rows after conditioning",
            title,
            df.loc[mask, COMPARISON_COLUMNS].drop_duplicates().shape[0],
            int(mask.sum()),
        )
        save_average_precision_heatmap(
            heat,
            denominator_heat,
            plots_dir,
            filename_stem,
            title,
            "Median log2 lift",
            denominator_note,
        )


def plot_median_ap_normalized_gain_heatmap(df: pd.DataFrame, plots_dir: Path) -> None:
    """Plot median AP normalized gain with explicit conditioning variants."""
    normalized_gain = pd.to_numeric(df["ap_normalized_gain"], errors="coerce")
    variants = [
        (
            pd.Series(True, index=df.index),
            "median_ap_normalized_gain_all_evaluable_heatmap",
            "Median AP normalized gain (all evaluable rows)",
            "Parentheses show evaluable rows with finite normalized gain.",
        ),
        (
            df["above_prevalence_method"],
            "median_ap_normalized_gain_above_prevalence_conditioned_heatmap",
            "Median AP normalized gain (above-prevalence rows)",
            "Parentheses show method rows where AP beats prevalence and normalized gain is finite.",
        ),
    ]
    for mask, filename_stem, title, denominator_note in variants:
        grouped = normalized_gain[mask].groupby(
            [df.loc[mask, column] for column in HEATMAP_GROUP_COLUMNS],
            observed=True,
        )
        heat, denominator_heat = heatmap_from_grouped_values(grouped.median(), grouped.count())
        LOGGER.info(
            "%s: %d matched blocks, %d rows after conditioning",
            title,
            df.loc[mask, COMPARISON_COLUMNS].drop_duplicates().shape[0],
            int(mask.sum()),
        )
        save_average_precision_heatmap(
            heat,
            denominator_heat,
            plots_dir,
            filename_stem,
            title,
            "Median normalized gain",
            denominator_note,
        )


def add_prioritization_strip_layer(
    ax,
    panel: pd.DataFrame,
    metric: str,
    prioritization_order: list[str],
) -> None:
    """Add the removable point overlay to one distribution facet."""
    sns.stripplot(
        data=panel,
        x="module_algorithm",
        y=metric,
        hue="prioritization_algorithm",
        order=MODULE_ORDER,
        hue_order=prioritization_order,
        palette=STRIP_POINT_PALETTE,
        dodge=True,
        jitter=0.22,
        size=1.15,
        alpha=0.30,
        linewidth=0,
        rasterized=True,
        legend=False,
        zorder=5,
        ax=ax,
    )


def set_module_count_tick_labels(
    ax,
    panel: pd.DataFrame,
    metric: str,
    drug_target_scope: str,
    drug_approval_scope: str,
) -> None:
    """Set module labels with per-prioritization-algorithm n annotations."""
    tick_labels = []
    for module_algorithm in MODULE_ORDER:
        counts = (
            panel.loc[panel["module_algorithm"] == module_algorithm]
            .groupby("prioritization_algorithm", observed=True)[metric]
            .count()
        )
        counts = counts[counts > 0]
        if counts.empty:
            n_text = "n=0 per PA"
        elif counts.nunique() == 1:
            n_text = f"n={int(counts.iloc[0])} per PA"
        else:
            LOGGER.warning(
                "Counts differ across prioritization algorithms for %s, %s, %s, %s: %s",
                metric,
                drug_target_scope,
                drug_approval_scope,
                module_algorithm,
                {PRIORITIZATION_LABELS.get(k, k): int(v) for k, v in counts.items()},
            )
            n_text = f"n={int(counts.min())}-{int(counts.max())} per PA"
        module_label = MODULE_LABELS[module_algorithm]
        tick_labels.append(f"{module_label}\n({n_text})")

    ax.set_xticks(range(len(MODULE_ORDER)))
    ax.set_xticklabels(tick_labels, rotation=0, ha="center")
    ax.set_xlim(-0.5, len(MODULE_ORDER) - 0.5)
    ax.tick_params(axis="x", labelbottom=True, pad=3)


def add_p_value_threshold_lines(df: pd.DataFrame, axes: np.ndarray) -> list[Line2D]:
    """Add raw p=0.05 and BH raw-p cutoff lines to -log10(p) facets."""
    threshold_handles = []
    p05_y = -np.log10(0.05)
    for ax in axes.flat:
        ax.axhline(p05_y, color="#d62728", linestyle="--", linewidth=VIOLIN_QUARTILE_LINEWIDTH, zorder=4)
    threshold_handles.append(Line2D([0], [0], color="#d62728", linestyle="--", linewidth=VIOLIN_QUARTILE_LINEWIDTH, label="p = 0.05"))

    if "significant" in df.columns and df["significant"].any():
        bh_cutoff = pd.to_numeric(
            df.loc[df["significant"], "empirical_DCG_based_p_value"],
            errors="coerce",
        ).max()
        if pd.notna(bh_cutoff) and bh_cutoff > 0:
            bh_y = -np.log10(bh_cutoff)
            for ax in axes.flat:
                ax.axhline(bh_y, color="#1f77b4", linestyle=(0, (2, 2)), linewidth=VIOLIN_QUARTILE_LINEWIDTH, zorder=4)
            threshold_handles.append(
                Line2D(
                    [0],
                    [0],
                    color="#1f77b4",
                    linestyle=(0, (2, 2)),
                    linewidth=VIOLIN_QUARTILE_LINEWIDTH,
                    label=f"BH cutoff p = {bh_cutoff:.2g}",
                )
            )
    return threshold_handles


def style_violin_quartile_lines(lines: list[Line2D]) -> None:
    """Style seaborn's repeating Q1, median, Q3 violin lines."""
    for line_idx, line in enumerate(lines):
        if line_idx % 3 == 1:
            line.set_color(VIOLIN_MEDIAN_COLOR)
            line.set_linestyle(VIOLIN_MEDIAN_LINESTYLE)
            line.set_linewidth(VIOLIN_MEDIAN_LINEWIDTH)
            line.set_zorder(VIOLIN_MEDIAN_ZORDER)
        else:
            line.set_color(VIOLIN_QUARTILE_COLOR)
            line.set_linestyle(VIOLIN_QUARTILE_LINESTYLE)
            line.set_linewidth(VIOLIN_QUARTILE_LINEWIDTH)
            line.set_zorder(VIOLIN_QUARTILE_ZORDER)


def plot_multirun_prioritization_distributions(df: pd.DataFrame, plots_dir: Path) -> None:
    """Create distribution plots for selected multirun prioritization metrics."""
    output_dir = plots_dir / "distribution_plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_df = df.copy()
    for column in ["module_algorithm", "prioritization_algorithm", "drug_target_scope", "drug_approval_scope"]:
        plot_df[column] = plot_df[column].astype(str)

    plot_specs = [
        (
            "neglog10_empirical_DCG_based_p_value",
            "-log10(empirical_DCG_based_p_value)",
            "neglog10_empirical_DCG_based_p_value_violin_strip.pdf",
        ),
        (
            "ap_normalized_gain",
            "AP normalized gain",
            "ap_normalized_gain_violin_strip.pdf",
        ),
        (
            "ap_log2_lift",
            "AP log2 lift",
            "ap_log2_lift_violin_strip.pdf",
        ),
    ]

    random_state = np.random.get_state()
    np.random.seed(STRIP_JITTER_RANDOM_SEED)
    try:
        for metric, y_label, filename in plot_specs:
            metric_df = plot_df.loc[plot_df[metric].notna()]
            fig, axes = plt.subplots(
                len(TARGET_SCOPE_ORDER),
                len(APPROVAL_SCOPE_ORDER),
                figsize=(18, 10),
                sharex=False,
                sharey=True,
            )

            for row_idx, drug_target_scope in enumerate(TARGET_SCOPE_ORDER):
                for col_idx, drug_approval_scope in enumerate(APPROVAL_SCOPE_ORDER):
                    ax = axes[row_idx, col_idx]
                    panel = metric_df[
                        (metric_df["drug_target_scope"] == drug_target_scope)
                        & (metric_df["drug_approval_scope"] == drug_approval_scope)
                    ]
                    panel_prioritization_order = TARGET_SCOPE_PRIORITIZATION_ORDER[drug_target_scope]
                    line_count_before_violin = len(ax.lines)
                    sns.violinplot(
                        data=panel,
                        x="module_algorithm",
                        y=metric,
                        hue="prioritization_algorithm",
                        order=MODULE_ORDER,
                        hue_order=panel_prioritization_order,
                        palette=PRIORITIZATION_PALETTE,
                        inner="quartile",
                        cut=0,
                        linewidth=0.8,
                        ax=ax,
                    )
                    style_violin_quartile_lines(ax.lines[line_count_before_violin:])

                    add_prioritization_strip_layer(ax, panel, metric, panel_prioritization_order)
                    set_module_count_tick_labels(ax, panel, metric, drug_target_scope, drug_approval_scope)
                    ax.set_title(
                        f"{TARGET_SCOPE_LABELS[drug_target_scope]} | {APPROVAL_SCOPE_LABELS[drug_approval_scope]}",
                        fontsize=11,
                    )
                    ax.set_xlabel("")
                    ax.set_ylabel(y_label if col_idx == 0 else "")
                    ax.set_axisbelow(True)
                    ax.grid(axis="y", color="0.82", linewidth=0.7, zorder=0)
                    ax.spines[["top", "right"]].set_visible(False)
                    legend = ax.get_legend()
                    if legend is not None:
                        legend.remove()

            threshold_handles = []
            if metric == "neglog10_empirical_DCG_based_p_value":
                threshold_handles = add_p_value_threshold_lines(df, axes)

            legend_handles = [
                Line2D(
                    [0],
                    [0],
                    color=PRIORITIZATION_PALETTE[prioritization_algorithm],
                    marker="o",
                    linestyle="",
                    markersize=6,
                    label=PRIORITIZATION_LABELS[prioritization_algorithm],
                )
                for prioritization_algorithm in PRIORITIZATION_ORDER
            ]
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=VIOLIN_QUARTILE_COLOR,
                    linestyle=VIOLIN_QUARTILE_LINESTYLE,
                    linewidth=VIOLIN_QUARTILE_LINEWIDTH,
                    label="Quartiles",
                )
            )
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=VIOLIN_MEDIAN_COLOR,
                    linestyle=VIOLIN_MEDIAN_LINESTYLE,
                    linewidth=VIOLIN_MEDIAN_LINEWIDTH,
                    label="Median",
                )
            )
            fig.legend(
                handles=legend_handles + threshold_handles,
                loc="outside lower center",
                ncols=3,
                frameon=False,
            )
            fig.suptitle(f"{y_label} by module and prioritization algorithm (violin + strip)", y=0.985)
            fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.17, wspace=0.08, hspace=0.26)
            output_pdf = output_dir / filename
            fig.savefig(output_pdf, dpi=DISTRIBUTION_RASTER_DPI)
            plt.close(fig)
            LOGGER.info("Saved distribution plot to %s", output_pdf)
    finally:
        np.random.set_state(random_state)


def scope_specific_significance_values(significance_pct: pd.DataFrame) -> pd.DataFrame:
    """Convert the all-diseases significance percentage table to long-form scope plot values.

    Args:
        significance_pct: All-diseases percentage table returned by `plot_significance_heatmaps`.

    Returns:
        Long-form table with module, prioritization, scope, and percent significant columns.
    """
    rows = []
    for module_algorithm in SEEDS_FIRST_MODULE_ORDER:
        for prioritization_algorithm in PRIORITIZATION_ORDER:
            for drug_approval_scope in APPROVAL_SCOPE_ORDER:
                for drug_target_scope in TARGET_SCOPE_ORDER:
                    row_key = (drug_target_scope, drug_approval_scope)
                    column_key = (module_algorithm, prioritization_algorithm)
                    significant_pct_value = significance_pct.loc[row_key, column_key]
                    if pd.isna(significant_pct_value):
                        continue
                    rows.append({
                        "module_algorithm": module_algorithm,
                        "prioritization_algorithm": prioritization_algorithm,
                        "drug_approval_scope": drug_approval_scope,
                        "drug_target_scope": drug_target_scope,
                        "significant_pct": significant_pct_value,
                    })
    return pd.DataFrame(rows)


def pair_with_seeds(plot_df: pd.DataFrame) -> pd.DataFrame:
    """Match each module to Seeds for the same ranking method and both scopes."""
    keys = ["prioritization_algorithm", "drug_approval_scope", "drug_target_scope"]
    is_seed = plot_df["module_algorithm"] == "no_tool"
    seeds = plot_df.loc[is_seed, keys + ["significant_pct"]].rename(columns={"significant_pct": "seeds_pct"})
    return plot_df.loc[~is_seed].merge(seeds, on=keys, validate="many_to_one")


def plot_scope_specific_significance_patterns(
    significance_pct: pd.DataFrame,
    output_pdf: Path,
    seeds_only: bool = False,
    prioritization_first: bool = False,
    show_group_labels: bool = True,
    lollipop: bool = False,
) -> None:
    """Plot all-diseases significance percentages as connected scope-specific patterns.

    Args:
        significance_pct: All-diseases percentage table shared with the all-diseases heatmap.
        output_pdf: Destination PDF path.
        seeds_only: Limit the plot to methods applied directly to seeds.
        prioritization_first: Group rows by prioritization algorithm instead of module.
        show_group_labels: Show the bold labels to the left of the row labels.
        lollipop: Overlay comparisons to matching Seeds values and omit the separate Seeds group.

    Writes:
        Scope-specific significance PDF at `output_pdf`.
    """
    if seeds_only and lollipop:
        raise ValueError("Lollipops require both Seeds and module results")
    plot_df = scope_specific_significance_values(significance_pct)
    if seeds_only:
        plot_df = plot_df.loc[plot_df["module_algorithm"] == "no_tool"].copy()
    elif lollipop:
        plot_df = pair_with_seeds(plot_df)
    prioritization_order = PRIORITIZATION_ORDER
    method_rows = (
        plot_df[["module_algorithm", "prioritization_algorithm"]]
        .drop_duplicates()
    )
    method_rows["module_order"] = method_rows["module_algorithm"].map(
        {value: index for index, value in enumerate(SEEDS_FIRST_MODULE_ORDER)}
    )
    method_rows["prioritization_order"] = method_rows["prioritization_algorithm"].map(
        {value: index for index, value in enumerate(prioritization_order)}
    )
    if prioritization_first:
        method_rows = method_rows.sort_values(["prioritization_order", "module_order"])
    else:
        method_rows = method_rows.sort_values(["module_order", "prioritization_order"])
    method_rows = method_rows.reset_index(drop=True)
    method_rows["y"] = np.arange(len(method_rows))
    plot_df = plot_df.merge(method_rows, on=["module_algorithm", "prioritization_algorithm"], how="left")

    scope_order = [(approval, target) for approval in APPROVAL_SCOPE_ORDER for target in TARGET_SCOPE_ORDER]
    x_min = 10 if seeds_only else 5
    x_max = 40

    fig_height = max(2.8, len(method_rows) * 0.70) if seeds_only else max(6.5, len(method_rows) * 0.28)
    fig, ax = plt.subplots(figsize=(9.5, fig_height), constrained_layout=True)
    for _, group in plot_df.groupby(["module_algorithm", "prioritization_algorithm"], sort=False):
        y = group["y"].iloc[0]
        prioritization_algorithm = group["prioritization_algorithm"].iloc[0]
        group_color = PRIORITIZATION_PALETTE[prioritization_algorithm]
        ax.hlines(
            y,
            group["significant_pct"].min(),
            group["significant_pct"].max(),
            color=group_color,
            linewidth=10,
            alpha=0.20,
            zorder=1,
        )

    if lollipop:
        # Keep each line on its lollipop endpoint, separating overlapping stems within the row.
        rows = plot_df.groupby("y")
        offsets = rows.cumcount() - (rows["y"].transform("size") - 1) / 2
        plot_df["y"] = plot_df["y"] + 0.12 * offsets
        ax.scatter(
            plot_df["seeds_pct"], plot_df["y"], color="0.65", s=21,
            edgecolors="white", linewidths=0.4, zorder=2.5,
        )

    for drug_approval_scope, drug_target_scope in scope_order:
        subset = plot_df[
            (plot_df["drug_approval_scope"] == drug_approval_scope)
            & (plot_df["drug_target_scope"] == drug_target_scope)
        ].sort_values("y")
        if lollipop:
            ax.hlines(
                subset["y"], subset["seeds_pct"], subset["significant_pct"],
                color=SCOPE_COLORS[drug_approval_scope], linestyle=TARGET_LINESTYLES[drug_target_scope],
                linewidth=1.0, alpha=0.65, zorder=2,
            )
        ax.plot(
            subset["significant_pct"],
            subset["y"],
            color=SCOPE_COLORS[drug_approval_scope],
            linestyle=TARGET_LINESTYLES[drug_target_scope],
            marker=TARGET_MARKERS[drug_target_scope],
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.0,
            alpha=0.75,
            zorder=3,
        )
        best_results = subset[subset["significant_pct"].eq(subset["significant_pct"].max())]
        ax.plot(
            best_results["significant_pct"],
            best_results["y"],
            color=SCOPE_COLORS[drug_approval_scope],
            linestyle="",
            marker=TARGET_MARKERS[drug_target_scope],
            markersize=9,
            markeredgecolor="white",
            markeredgewidth=0.5,
            alpha=0.75,
            zorder=4,
        )

    if prioritization_first:
        row_groups = method_rows.groupby("prioritization_algorithm", sort=False)
        group_labels = {
            algorithm: PRIORITIZATION_LABELS[algorithm] for algorithm in prioritization_order
        }
    else:
        row_groups = method_rows.groupby("module_algorithm", sort=False)
        group_labels = MODULE_LABELS
    for group_key, group_rows in row_groups:
        if show_group_labels:
            ax.text(
                -0.085,
                group_rows["y"].mean(),
                group_labels[group_key],
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=9,
                fontweight="bold",
                clip_on=False,
            )
        if group_rows["y"].max() < method_rows["y"].max():
            ax.hlines(
                group_rows["y"].max() + 0.5,
                xmin=x_min,
                xmax=x_max,
                color="0.70",
                linewidth=1.1,
                zorder=0,
            )

    ax.set_yticks(method_rows["y"])
    if prioritization_first:
        ax.set_yticklabels([MODULE_LABELS[value] for value in method_rows["module_algorithm"]], fontsize=9)
    else:
        ax.set_yticklabels([PRIORITIZATION_LABELS[value] for value in method_rows["prioritization_algorithm"]], fontsize=9)
    ax.invert_yaxis()
    if seeds_only:
        ax.set_ylim(len(method_rows) - 0.75, -0.25)
    ax.set_xlim(x_min, x_max)
    ax.set_xticks(np.arange(x_min, x_max + 1, 5))
    ax.set_xlabel("% significant diseases")
    ax.grid(axis="x", color="0.90", linewidth=0.8)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.spines[["top", "right"]].set_visible(False)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=SCOPE_COLORS[drug_approval_scope],
            marker=TARGET_MARKERS[drug_target_scope],
            linestyle=TARGET_LINESTYLES[drug_target_scope],
            markersize=5,
            linewidth=1.0,
        label=(
            f"{APPROVAL_SCOPE_LABELS[drug_approval_scope]}, "
            f"{'Direct' if drug_target_scope == 'direct_targets_only' else 'Indirect'}"
        ),
        )
        for drug_approval_scope, drug_target_scope in scope_order
    ]
    if lollipop:
        legend_handles.append(Line2D([], [], color="0.65", marker="o", linestyle="", markersize=5, label="Seeds"))
    fig.legend(handles=legend_handles, loc="outside lower center", ncols=3 if lollipop else 2, frameon=False)
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved scope-specific significance plot to %s", output_pdf)


def scope_significance_counts(results: pd.DataFrame) -> pd.DataFrame:
    """Count significant diseases per method for one approval scope, keeping structural gaps."""
    flags = results.pivot(index="disease_id", columns=[*METHOD_COLUMNS, "drug_target_scope"], values="significant")
    if flags.isna().any().any():
        raise ValueError("Target scope comparisons require the same diseases for each method")
    counts = flags.sum().unstack("drug_target_scope")
    for target, algorithms in TARGET_SCOPE_PRIORITIZATION_ORDER.items():
        expected = pd.MultiIndex.from_product([MODULE_ORDER, algorithms])
        if target not in counts or set(counts[target].dropna().index) != set(expected):
            raise ValueError(f"Unexpected method combinations for {target}")
    return counts


def draw_significance_rate_by_scope(ax, results: pd.DataFrame) -> None:
    """Show every compatible method, testing only the methods available in both scopes."""
    jitter = np.random.default_rng(STRIP_JITTER_RANDOM_SEED)
    for i, approval in enumerate(APPROVAL_SCOPE_ORDER):
        group = results.loc[results["drug_approval_scope"] == approval]
        n = group["disease_id"].nunique()
        counts = scope_significance_counts(group)
        paired = counts.dropna()
        # The denominator is shared. Integer differences preserve exact ties for Wilcoxon.
        changes = paired["direct_and_indirect_targets"] - paired["direct_targets_only"]
        p = wilcoxon(changes, alternative="two-sided").pvalue
        print(f"{approval}: {len(paired)} pairs, median change {100 * changes.median() / n:+.2f} pp, p={p:.6g}")

        left = 1 + 2.4 * i
        color = SCOPE_COLORS[approval]
        rates = 100 * counts / n
        for j, target in enumerate(TARGET_SCOPE_ORDER):
            x = left + j
            values = rates[target].dropna().to_numpy()
            ax.boxplot(
                values, positions=[x], widths=0.56, showfliers=False, manage_ticks=False,
                boxprops={"color": color, "linestyle": TARGET_LINESTYLES[target], "linewidth": 1.2},
                medianprops={"color": color, "linewidth": 1.6},
                whiskerprops={"color": color}, capprops={"color": color},
            )
            ax.scatter(
                x + jitter.permutation(np.linspace(-0.23, 0.23, len(values))), values,
                color=color, marker=TARGET_MARKERS[target], edgecolor="white", linewidth=0.5,
                s=24 if j == 0 else 32, zorder=3,
            )
        y = rates.max().max() + 2
        ax.plot([left, left, left + 1, left + 1], [y - 1, y, y, y - 1], color="#333333", lw=0.8)
        ax.text(left + 0.5, y + 0.4, f"$p$ = {p:.3f}", ha="center", va="bottom")
        ax.text(left + 0.5, -0.16, f"{APPROVAL_SCOPE_LABELS[approval]} ({n:,} diseases)",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontweight="semibold")

    ax.set_xticks([1, 2, 3.4, 4.4], ["Direct", "Direct + indirect"] * 2)
    ax.set_xlim(0.45, 4.95)
    ax.set_ylabel("Diseases with significant\nDCG enrichment (%)")
    ax.set_ylim(0, 46)
    ax.set_yticks(np.arange(0, 41, 10))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def plot_significance_rate_by_scope(evaluable_results_df: pd.DataFrame, output_pdf: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    draw_significance_rate_by_scope(ax, evaluable_results_df)
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_pooled_scope_p_value_distributions(df: pd.DataFrame, output_pdf: Path) -> None:
    """Plot pooled empirical DCG p-value boxplots by scope."""
    plot_df = df.loc[
        df["empirical_DCG_based_p_value"].notna(),
        ["drug_approval_scope", "drug_target_scope", "empirical_DCG_based_p_value"],
    ].copy()
    scope_order = [(approval, target) for approval in APPROVAL_SCOPE_ORDER for target in TARGET_SCOPE_ORDER]
    scope_colors = {
        ("approved_only", "direct_targets_only"): "#4D4D4D",
        ("approved_only", "direct_and_indirect_targets"): "#A3A3A3",
        ("all_drugs", "direct_targets_only"): "#B84F8E",
        ("all_drugs", "direct_and_indirect_targets"): "#E0A0BF",
    }
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    scope_labels = []
    p_value_distributions = []
    for approval, target in scope_order:
        scope_p_values = plot_df.loc[
            (plot_df["drug_approval_scope"] == approval)
            & (plot_df["drug_target_scope"] == target),
            "empirical_DCG_based_p_value",
        ].to_numpy()
        p_value_distributions.append(-np.log10(scope_p_values))
        scope_labels.append(
            f"{'Approved' if approval == 'approved_only' else 'All drugs'}\n"
            f"{'Direct' if target == 'direct_targets_only' else 'Indirect'}\n"
            f"N={len(scope_p_values):,} tests"
        )
    boxplot_parts = ax.boxplot(
        p_value_distributions,
        positions=np.arange(1, len(scope_labels) + 1),
        widths=0.62,
        whis=(0, 100),
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#E69F00", "linewidth": 2.0},
    )
    for box, scope in zip(boxplot_parts["boxes"], scope_order):
        box.set_facecolor(scope_colors[scope])
        box.set_edgecolor("#333333")
        box.set_alpha(0.8)
        box.set_linewidth(0.9)
    ax.set_xticks(np.arange(1, len(scope_labels) + 1), scope_labels, fontsize=8)
    ax.set_ylim(-0.35, 4.25)
    ax.set_yticks(np.arange(0, 4.1, 1), ["0 (p=1)", "1", "2", "3", "4 (resolution floor)"])
    ax.set_xlabel("Drug background and target scope")
    ax.set_ylabel(r"$-\log_{10}$(empirical DCG p-value)")
    ax.set_title("Empirical DCG p-values by scope")
    ax.grid(axis="y", color="0.90", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(top=0.82, bottom=0.22, left=0.10, right=0.98)
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_significance_heatmaps(
    df: pd.DataFrame,
    plots_dir: Path,
    disease_stratum_label: str | None = None,
) -> pd.DataFrame:
    """Build and render significance heatmaps, returning all-diseases percentages for reuse.

    Args:
        df: Evaluable multirun results with BH significance already assigned.
        plots_dir: Base plot output directory.
        disease_stratum_label: Optional population label included in heatmap titles.

    Returns:
        All-diseases significance percentage table for reuse by non-heatmap plots.

    Writes:
        Heatmap PDFs and existing heatmap TSV value tables under `plots_dir`.
    """
    heatmap_dir = plots_dir / "significance_heatmaps"
    table_dir = heatmap_dir / "tables"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    all_diseases_significance_pct = build_all_diseases_significance_heatmap(df)
    all_diseases_denominators = build_all_diseases_denominator_heatmap(df)
    returned_diseases_heat, missing_counts = build_returned_diseases_significance_heatmap(df)
    returned_diseases_denominators = all_diseases_denominators - missing_counts

    all_diseases_title = "Percentage significant across all diseases"
    returned_diseases_title = "Percentage significant conditional on returned diseases"
    if disease_stratum_label is not None:
        stratum_title = f" — {disease_stratum_label}"
        all_diseases_title += stratum_title
        returned_diseases_title += stratum_title

    save_heatmap_tsv(all_diseases_significance_pct, table_dir / "significant_pct_all_diseases_heatmap.tsv")
    save_heatmap_tsv(returned_diseases_heat, table_dir / "significant_pct_returned_diseases_heatmap.tsv")
    save_heatmap_tsv(missing_counts, table_dir / "significant_pct_returned_diseases_missing_counts.tsv")

    plot_grouped_heatmap(
        all_diseases_significance_pct,
        all_diseases_title,
        "% significant",
        heatmap_dir / "significant_pct_all_diseases_heatmap.pdf",
        denominators=all_diseases_denominators,
        denominator_note="Parentheses show the evaluable-disease denominator for each row.",
    )
    plot_grouped_heatmap(
        returned_diseases_heat,
        returned_diseases_title,
        "% significant among returned",
        heatmap_dir / "significant_pct_returned_diseases_heatmap.pdf",
        denominators=returned_diseases_denominators,
        denominator_note="Parentheses show the returned-disease denominator for each cell.",
    )
    return all_diseases_significance_pct


def parse_mondo_id_list(value: object) -> list[str]:
    """Parse one JSON-encoded MONDO relation list."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if pd.isna(value):
        return []
    parsed = json.loads(str(value))
    if not isinstance(parsed, list):
        raise ValueError(f"Expected a JSON list of MONDO IDs, got {type(parsed).__name__}")
    return [str(item) for item in parsed]


def load_mondo_category_membership(
    relations_tsv: Path,
    disorder_csv: Path,
    analyzed_disease_ids: set[str],
    minimum_category_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame, set[str], int]:
    """Load precomputed ancestors and build direct-human category membership."""
    if minimum_category_size < 1:
        raise ValueError("minimum_category_size must be at least 1")

    LOGGER.info("Reading MONDO category relations from %s", relations_tsv)
    relations = pd.read_csv(
        relations_tsv,
        sep="\t",
        usecols=MONDO_RELATION_COLUMNS,
        converters={
            "mondo_parent_ids": parse_mondo_id_list,
            "mondo_ancestor_ids": parse_mondo_id_list,
        },
    )
    relations["disease_id"] = relations["disease_id"].astype(str)
    direct_human_roots = set(
        relations.loc[
            relations["mondo_parent_ids"].map(lambda values: HUMAN_DISEASE_MONDO in values),
            "disease_id",
        ]
    )
    LOGGER.info("Found %d direct children of human disease", len(direct_human_roots))

    relations_by_disease = relations.set_index("disease_id")
    membership_rows: list[dict[str, str]] = []
    assigned_disease_ids: set[str] = set()
    for disease_id in sorted(analyzed_disease_ids):
        if disease_id not in relations_by_disease.index:
            continue
        ancestors = set(relations_by_disease.at[disease_id, "mondo_ancestor_ids"])
        category_ids = (ancestors | {disease_id}) & direct_human_roots
        for category_id in sorted(category_ids):
            membership_rows.append({"disease_id": disease_id, "category_id": category_id})
        if category_ids:
            assigned_disease_ids.add(disease_id)

    membership = pd.DataFrame(membership_rows, columns=["disease_id", "category_id"])
    if membership.empty:
        raise ValueError("No analyzed diseases could be assigned to a direct human-disease category")

    category_sizes = (
        membership.groupby("category_id", observed=True)["disease_id"]
        .nunique()
        .rename("category_size_overall")
        .reset_index()
    )
    LOGGER.info(
        "Direct-human categories with analyzed diseases: %d; retaining %d with n >= %d",
        len(category_sizes),
        int(category_sizes["category_size_overall"].ge(minimum_category_size).sum()),
        minimum_category_size,
    )
    category_sizes = category_sizes[
        category_sizes["category_size_overall"] >= minimum_category_size
    ]
    if category_sizes.empty:
        raise ValueError(
            f"No direct human-disease category has at least {minimum_category_size} analyzed diseases"
        )

    disorder_names = pd.read_csv(
        disorder_csv,
        usecols=["primaryDomainId", "displayName"],
    ).rename(
        columns={"primaryDomainId": "category_id", "displayName": "category_name"}
    )
    category_sizes = category_sizes.merge(disorder_names, on="category_id", how="left")
    category_sizes["category_name"] = category_sizes["category_name"].fillna(
        category_sizes["category_id"]
    )
    category_sizes = category_sizes.sort_values(
        ["category_size_overall", "category_name", "category_id"],
        ascending=[False, True, True],
        kind="stable",
    ).reset_index(drop=True)

    retained_category_ids = set(category_sizes["category_id"])
    membership = membership[membership["category_id"].isin(retained_category_ids)]
    unassigned_disease_ids = analyzed_disease_ids - assigned_disease_ids
    return membership, category_sizes, unassigned_disease_ids, len(direct_human_roots)


def coerce_significance_flags(values: pd.Series) -> pd.Series:
    """Return strict boolean significance flags from boolean or string input."""
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.fillna(False).astype(bool)

    normalized = values.astype("string").str.strip().str.lower()
    mapping = {"true": True, "false": False, "1": True, "0": False}
    invalid = normalized.notna() & ~normalized.isin(mapping)
    if invalid.any():
        invalid_values = sorted(set(normalized[invalid].astype(str)))
        raise ValueError(f"Unsupported significance values: {invalid_values}")
    return normalized.map(mapping).fillna(False).astype(bool)


def build_mondo_method_index() -> pd.MultiIndex:
    """Return the requested target/approval/module/prioritization row order."""
    rows = [
        (target_scope, approval_scope, module_algorithm, prioritization_algorithm)
        for target_scope in TARGET_SCOPE_ORDER
        for approval_scope in APPROVAL_SCOPE_ORDER
        for module_algorithm in MODULE_ORDER
        for prioritization_algorithm in TARGET_SCOPE_PRIORITIZATION_ORDER[target_scope]
    ]
    return pd.MultiIndex.from_tuples(rows, names=MONDO_METHOD_INDEX_NAMES)


def build_mondo_significance_matrix(
    df: pd.DataFrame,
    complete_disease_ids: pd.Index,
) -> pd.DataFrame:
    """Return the complete disease-by-method matrix of global BH significance calls."""
    required_columns = MONDO_METHOD_INDEX_NAMES + ["disease_id", "significant"]
    missing_columns = sorted(set(required_columns) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing multirun columns for MONDO category heatmap: {missing_columns}")

    complete_disease_ids = pd.Index(
        sorted(set(complete_disease_ids.astype(str))),
        name="disease_id",
    )
    analysis_df = df.loc[
        df["disease_id"].astype(str).isin(complete_disease_ids),
        required_columns,
    ]
    analysis_df = analysis_df.assign(
        **{
            column: analysis_df[column].astype(str)
            for column in MONDO_METHOD_INDEX_NAMES + ["disease_id"]
        }
    )
    analysis_df = analysis_df.assign(
        significant=coerce_significance_flags(analysis_df["significant"])
    )
    duplicate_mask = analysis_df.duplicated(
        ["disease_id", *MONDO_METHOD_INDEX_NAMES],
        keep=False,
    )
    if duplicate_mask.any():
        raise ValueError(
            "MONDO complete-case significance matrix contains duplicate disease-method rows"
        )

    method_index = build_mondo_method_index()
    matrix = analysis_df.pivot(
        index="disease_id",
        columns=MONDO_METHOD_INDEX_NAMES,
        values="significant",
    ).reindex(index=complete_disease_ids, columns=method_index)
    if matrix.shape != (len(complete_disease_ids), len(method_index)):
        raise ValueError(
            "Unexpected MONDO significance matrix shape: "
            f"{matrix.shape}, expected {(len(complete_disease_ids), len(method_index))}"
        )
    missing_value_count = int(matrix.isna().sum().sum())
    if missing_value_count:
        raise ValueError(
            "MONDO complete-case significance matrix contains "
            f"{missing_value_count} missing disease-method values"
        )

    matrix = matrix.astype(bool)
    LOGGER.info(
        "MONDO complete-case significance matrix: %d diseases x %d methods",
        matrix.shape[0],
        matrix.shape[1],
    )
    return matrix


def build_mondo_category_significance_table(
    significance_matrix: pd.DataFrame,
    membership: pd.DataFrame,
    categories: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build complete-case category percentages and their long-form value table."""
    category_ids = categories["category_id"].tolist()
    method_index = build_mondo_method_index()
    if not significance_matrix.columns.equals(method_index):
        raise ValueError("MONDO significance matrix does not contain the expected method index")
    heat = pd.DataFrame(index=method_index, columns=category_ids, dtype=float)
    category_info = categories.set_index("category_id").to_dict("index")
    members_by_category = membership.groupby("category_id", observed=True)["disease_id"].agg(list)
    long_rows: list[dict[str, object]] = []
    for category_id in category_ids:
        member_ids = pd.Index(members_by_category[category_id]).astype(str)
        unknown_member_ids = member_ids.difference(significance_matrix.index)
        if not unknown_member_ids.empty:
            raise ValueError(
                f"MONDO category {category_id} contains diseases outside the complete-case matrix: "
                + ", ".join(unknown_member_ids)
            )
        group_matrix = significance_matrix.loc[member_ids]
        denominator = len(group_matrix)
        expected_denominator = int(category_info[category_id]["category_size_overall"])
        if denominator != expected_denominator:
            raise ValueError(
                f"MONDO category {category_id} has {denominator} matrix diseases but "
                f"category_size_overall={expected_denominator}"
            )
        significant_counts = group_matrix.sum(axis=0).astype(int)
        percentages = 100.0 * significant_counts / denominator
        heat[category_id] = percentages
        info = category_info[category_id]
        for method_key in method_index:
            target_scope, approval_scope, module_algorithm, prioritization_algorithm = method_key
            significant_count = int(significant_counts.loc[method_key])
            long_rows.append({
                "drug_target_scope": target_scope,
                "drug_approval_scope": approval_scope,
                "module_algorithm": module_algorithm,
                "prioritization_algorithm": prioritization_algorithm,
                "category_id": category_id,
                "category_name": info["category_name"],
                "category_size_overall": int(info["category_size_overall"]),
                "evaluable_disease_count": denominator,
                "significant_disease_count": significant_count,
                "significant_percentage": float(percentages.loc[method_key]),
            })

    return heat, pd.DataFrame(long_rows)


def calculate_mondo_category_permutation_tests(
    significance_matrix: pd.DataFrame,
    heat: pd.DataFrame,
    membership: pd.DataFrame,
    categories: pd.DataFrame,
    permutation_count: int,
    permutation_seed: int,
) -> pd.DataFrame:
    """Calculate shared-row permutation inference for complete-case MONDO groups."""
    if permutation_count < 2:
        raise ValueError("permutation_count must be at least 2")
    if permutation_seed < 0:
        raise ValueError("permutation_seed must be non-negative")

    category_ids = categories["category_id"].tolist()
    disease_scores = significance_matrix.mean(axis=1).to_numpy(dtype=float)
    disease_index = significance_matrix.index
    members_by_category = membership.groupby("category_id", observed=True)["disease_id"].agg(list)
    category_positions: list[np.ndarray] = []
    observed_statistics = np.empty(len(category_ids), dtype=float)
    for category_index, category_id in enumerate(category_ids):
        member_positions = disease_index.get_indexer(
            pd.Index(members_by_category[category_id]).astype(str)
        )
        if (member_positions < 0).any():
            raise ValueError(f"MONDO category {category_id} has members outside the matrix")
        category_positions.append(member_positions)
        observed_statistics[category_index] = disease_scores[member_positions].mean()

    displayed_statistics = heat.mean(axis=0).reindex(category_ids).to_numpy(dtype=float) / 100.0
    if not np.allclose(observed_statistics, displayed_statistics, rtol=0, atol=1e-12):
        max_difference = float(np.max(np.abs(observed_statistics - displayed_statistics)))
        raise ValueError(
            "MONDO permutation statistics do not match displayed row means; "
            f"maximum absolute difference={max_difference:.3g}"
        )

    rng = np.random.default_rng(permutation_seed)
    null_statistics = np.empty((permutation_count, len(category_ids)), dtype=float)
    disease_count = len(disease_scores)
    for batch_start in range(0, permutation_count, MONDO_PERMUTATION_BATCH_SIZE):
        batch_stop = min(batch_start + MONDO_PERMUTATION_BATCH_SIZE, permutation_count)
        batch_size = batch_stop - batch_start
        permutation_indices = np.empty((batch_size, disease_count), dtype=np.int32)
        for permutation_indices_row in permutation_indices:
            permutation_indices_row[:] = rng.permutation(disease_count)
        for category_index, member_positions in enumerate(category_positions):
            assigned_profiles = permutation_indices[:, member_positions]
            null_statistics[batch_start:batch_stop, category_index] = disease_scores[
                assigned_profiles
            ].mean(axis=1)
        if batch_stop == permutation_count or (
            batch_stop * 10 // permutation_count > batch_start * 10 // permutation_count
        ):
            LOGGER.info(
                "MONDO permutations: %d/%d complete",
                batch_stop,
                permutation_count,
            )

    theoretical_null_mean = float(disease_scores.mean())
    empirical_null_means = null_statistics.mean(axis=0)
    empirical_null_sds = null_statistics.std(axis=0, ddof=1)
    null_mean_mcses = empirical_null_sds / np.sqrt(permutation_count)
    zero_variance = np.isclose(empirical_null_sds, 0, rtol=0, atol=1e-15)
    inconsistent_zero_variance = zero_variance & ~np.isclose(
        observed_statistics,
        empirical_null_means,
        rtol=0,
        atol=1e-12,
    )
    if inconsistent_zero_variance.any():
        inconsistent_categories = [
            category_ids[index] for index in np.flatnonzero(inconsistent_zero_variance)
        ]
        raise ValueError(
            "Zero-variance MONDO null distribution disagrees with the observed statistic for: "
            + ", ".join(inconsistent_categories)
        )

    observed_z = np.zeros(len(category_ids), dtype=float)
    null_z = np.zeros_like(null_statistics)
    variable_categories = ~zero_variance
    observed_z[variable_categories] = (
        observed_statistics[variable_categories] - empirical_null_means[variable_categories]
    ) / empirical_null_sds[variable_categories]
    null_z[:, variable_categories] = (
        null_statistics[:, variable_categories] - empirical_null_means[variable_categories]
    ) / empirical_null_sds[variable_categories]
    absolute_observed_z = np.abs(observed_z)
    absolute_null_z = np.abs(null_z)
    raw_p_values = (
        1 + (absolute_null_z >= absolute_observed_z).sum(axis=0)
    ) / (permutation_count + 1)
    permutation_max_absolute_z = absolute_null_z.max(axis=1)
    adjusted_p_values = (
        1
        + (
            permutation_max_absolute_z[:, np.newaxis]
            >= absolute_observed_z[np.newaxis, :]
        ).sum(axis=0)
    ) / (permutation_count + 1)
    observed_max_absolute_z = float(absolute_observed_z.max())
    omnibus_p_value = float(
        (1 + (permutation_max_absolute_z >= observed_max_absolute_z).sum())
        / (permutation_count + 1)
    )
    if (adjusted_p_values < raw_p_values).any():
        raise AssertionError("A maxT-adjusted p-value is smaller than its raw p-value")
    most_extreme_categories = np.isclose(
        absolute_observed_z,
        observed_max_absolute_z,
        rtol=1e-9,
        atol=1e-12,
    )
    if not np.allclose(
        adjusted_p_values[most_extreme_categories],
        omnibus_p_value,
        rtol=0,
        atol=0,
    ):
        raise AssertionError(
            "The omnibus p-value does not match the adjusted p-value of the most extreme group"
        )

    null_center_deviations = np.abs(empirical_null_means - theoretical_null_mean)
    null_center_mcse_units = np.divide(
        null_center_deviations,
        null_mean_mcses,
        out=np.zeros_like(null_center_deviations),
        where=null_mean_mcses > 0,
    )
    maximum_null_center_deviation = float(null_center_deviations.max())
    maximum_null_center_mcse_units = float(null_center_mcse_units.max())
    LOGGER.info(
        "MONDO theoretical null mean: %.4f%%; maximum empirical deviation: %.4f "
        "percentage points (%.2f Monte Carlo SE)",
        100.0 * theoretical_null_mean,
        100.0 * maximum_null_center_deviation,
        maximum_null_center_mcse_units,
    )
    if maximum_null_center_mcse_units > 5:
        LOGGER.warning(
            "MONDO empirical null means deviate from the common center by up to %.2f "
            "Monte Carlo SE",
            maximum_null_center_mcse_units,
        )

    differences = observed_statistics - empirical_null_means
    directions = np.where(
        np.isclose(differences, 0, rtol=0, atol=1e-12),
        "at_null",
        np.where(differences > 0, "higher", "lower"),
    )
    category_info = categories.set_index("category_id").to_dict("index")
    rows: list[dict[str, object]] = []
    for category_index, category_id in enumerate(category_ids):
        info = category_info[category_id]
        rows.append({
            "category_id": category_id,
            "category_name": info["category_name"],
            "complete_case_disease_count": int(info["category_size_overall"]),
            "observed_mean_significant_percentage": 100.0 * observed_statistics[category_index],
            "theoretical_null_mean_percentage": 100.0 * theoretical_null_mean,
            "empirical_null_mean_percentage": 100.0 * empirical_null_means[category_index],
            "empirical_null_sd_percentage_points": 100.0 * empirical_null_sds[category_index],
            "empirical_null_mean_mcse_percentage_points": 100.0 * null_mean_mcses[category_index],
            "standardized_effect_z": observed_z[category_index],
            "direction": directions[category_index],
            "raw_two_sided_p_value": raw_p_values[category_index],
            "maxT_adjusted_two_sided_p_value": adjusted_p_values[category_index],
            "global_omnibus_p_value": omnibus_p_value,
            "permutation_count": permutation_count,
            "permutation_seed": permutation_seed,
        })

    LOGGER.info(
        "MONDO permutation omnibus test: max |Z|=%.3f, p=%.6g",
        observed_max_absolute_z,
        omnibus_p_value,
    )
    return pd.DataFrame(rows)


def find_best_mean_rows_and_columns(
    matrix: pd.DataFrame,
) -> tuple[list[object], list[object], float, float]:
    """Return all rows and columns tied for the highest finite equal-cell mean."""
    row_means = matrix.mean(axis=1, skipna=True)
    column_means = matrix.mean(axis=0, skipna=True)
    finite_row_means = row_means[np.isfinite(row_means)]
    finite_column_means = column_means[np.isfinite(column_means)]

    best_row_mean = float(finite_row_means.max()) if not finite_row_means.empty else np.nan
    best_column_mean = (
        float(finite_column_means.max()) if not finite_column_means.empty else np.nan
    )
    best_rows = (
        row_means.index[
            np.isclose(row_means, best_row_mean, rtol=1e-9, atol=1e-12, equal_nan=False)
        ].tolist()
        if np.isfinite(best_row_mean)
        else []
    )
    best_columns = (
        column_means.index[
            np.isclose(
                column_means,
                best_column_mean,
                rtol=1e-9,
                atol=1e-12,
                equal_nan=False,
            )
        ].tolist()
        if np.isfinite(best_column_mean)
        else []
    )
    return best_rows, best_columns, best_row_mean, best_column_mean


def plot_mondo_category_complex_heatmap(
    heat: pd.DataFrame,
    categories: pd.DataFrame,
    permutation_tests: pd.DataFrame,
    output_pdf: Path,
    permutation_count: int,
    include_maxT_annotations: bool = True,
) -> None:
    """Render the category-by-method percentages with scope-aware clustering."""
    category_matrix = heat.T.reindex(categories["category_id"])
    row_labels = [
        f"{row.category_name} (n={row.category_size_overall:,})"
        for row in categories.itertuples(index=False)
    ]
    category_matrix.index = row_labels
    if include_maxT_annotations:
        permutation_info = permutation_tests.set_index("category_id").reindex(
            categories["category_id"]
        )
        adjusted_p_values = pd.to_numeric(
            permutation_info["maxT_adjusted_two_sided_p_value"],
            errors="coerce",
        )
        if (
            adjusted_p_values.isna().any()
            or adjusted_p_values.le(0).any()
            or adjusted_p_values.gt(1).any()
        ):
            raise ValueError("Invalid maxT-adjusted p-values for MONDO row annotation")
        adjusted_p_values.index = row_labels
        negative_log10_adjusted_p = -np.log10(adjusted_p_values)
        maximum_negative_log10_p = -np.log10(1.0 / (permutation_count + 1))
        permutation_significant_rows = set(
            adjusted_p_values.index[adjusted_p_values <= 0.05]
        )
    column_metadata = pd.DataFrame(index=category_matrix.columns)
    column_metadata["Target scope"] = [
        TARGET_SCOPE_LABELS[column[0]] for column in category_matrix.columns
    ]
    column_metadata["Approval scope"] = [
        APPROVAL_SCOPE_LABELS[column[1]] for column in category_matrix.columns
    ]
    column_metadata["Module algorithm"] = [
        MODULE_LABELS[column[2]] for column in category_matrix.columns
    ]
    column_metadata["Prioritization algorithm"] = [
        PRIORITIZATION_LABELS[column[3]] for column in category_matrix.columns
    ]
    annotation_colors = {
        "Target scope": TARGET_SCOPE_PALETTE,
        "Approval scope": APPROVAL_SCOPE_PALETTE,
        "Module algorithm": MODULE_PALETTE,
        "Prioritization algorithm": {
            PRIORITIZATION_LABELS[algorithm]: color
            for algorithm, color in PRIORITIZATION_PALETTE.items()
        },
    }
    annotation_tracks = {
        column: anno_simple(
            column_metadata[column],
            colors=annotation_colors[column],
            height=8,
            legend=False,
        )
        for column in column_metadata.columns
    }
    row_means = category_matrix.mean(axis=1, skipna=True)
    column_means = category_matrix.mean(axis=0, skipna=True)
    annotation_tracks["Mean BH-significant (%)"] = anno_barplot(
        column_means,
        colors="#333333",
        height=28,
        legend=False,
        ylim=(0, 45),
        edgecolor="none",
    )
    top_annotation = HeatmapAnnotation(
        axis=1,
        label_kws={"visible": False},
        verbose=0,
        **annotation_tracks,
    )
    left_annotation_tracks = {}
    if include_maxT_annotations:
        left_annotation_tracks["-log10 maxT-adjusted p"] = anno_barplot(
            negative_log10_adjusted_p,
            colors="#333333",
            height=30,
            legend=False,
            ylim=(0, maximum_negative_log10_p),
            edgecolor="none",
        )
    left_annotation_tracks["Mean (%)"] = anno_barplot(
        row_means,
        colors="#333333",
        height=30,
        legend=False,
        ylim=(0, 45),
        edgecolor="none",
    )
    left_annotation = HeatmapAnnotation(
        axis=0,
        label_kws={"visible": False},
        wgap=8,
        verbose=0,
        **left_annotation_tracks,
    )

    missing_values = category_matrix.isna()
    plot_matrix = category_matrix.fillna(0)
    best_rows, best_columns, _, _ = find_best_mean_rows_and_columns(category_matrix)
    row_cluster = len(plot_matrix) > 1
    col_cluster = plot_matrix.shape[1] > 1
    scope_group_order = [
        f"{TARGET_SCOPE_LABELS[target_scope]} | {APPROVAL_SCOPE_LABELS[approval_scope]}"
        for target_scope in TARGET_SCOPE_ORDER
        for approval_scope in APPROVAL_SCOPE_ORDER
    ]
    column_scope_groups = pd.Series(
        [
            f"{TARGET_SCOPE_LABELS[column[0]]} | {APPROVAL_SCOPE_LABELS[column[1]]}"
            for column in category_matrix.columns
        ],
        index=category_matrix.columns,
        name="Target and approval scope",
    )
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.size": 10,
        "font.weight": "bold",
        "axes.labelsize": 10,
        "axes.labelweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "legend.title_fontsize": 10,
    }):
        figure_width = 18 if include_maxT_annotations else 16
        fig = plt.figure(figsize=(figure_width, 14.5))
        fig.subplots_adjust(left=0.18, right=0.97, bottom=0.09, top=0.88)
        cluster_map = ClusterMapPlotter(
            data=plot_matrix,
            top_annotation=top_annotation,
            left_annotation=left_annotation,
            row_cluster=row_cluster,
            col_cluster=col_cluster,
            col_split=column_scope_groups,
            col_split_order=scope_group_order,
            col_split_gap=1.0,
            row_cluster_method="ward",
            col_cluster_method="ward",
            row_cluster_metric="euclidean",
            col_cluster_metric="euclidean",
            show_rownames=True,
            show_colnames=False,
            row_names_side="right",
            yticklabels_kws={"labelsize": 12},
            row_dendrogram=row_cluster,
            col_dendrogram=col_cluster,
            tree_kws={"colors": "#4d4d4d", "linewidth": 0.9},
            cmap="viridis",
            vmin=0,
            vmax=100,
            mask=missing_values,
            annot=False,
            label="% significant",
            plot_legend=False,
            rasterized=True,
            verbose=0,
        )
        for row_label in cluster_map.ax_heatmap.get_yticklabels():
            if "\n" in row_label.get_text():
                row_label.set_linespacing(0.9)
        annotation_axis_label_artists = []
        for row_group_index, rows in enumerate(cluster_map.row_order):
            if include_maxT_annotations:
                p_value_threshold = -np.log10(0.05)
                p_value_axis = left_annotation.axes[row_group_index, 0]
                p_value_axis.axvline(0, color="#333333", linewidth=1.2, zorder=20)
                p_value_axis.set_xticks(
                    [0, p_value_threshold, maximum_negative_log10_p]
                )
                p_value_axis.set_xlim(maximum_negative_log10_p, -0.1)
                p_value_axis.set_xticklabels(
                    ["0", f"{p_value_threshold:.1f}", f"{maximum_negative_log10_p:.0f}"],
                    rotation=0,
                    ha="center",
                )
                p_value_axis.tick_params(
                    axis="x", bottom=True, labelbottom=True, length=4, width=1, pad=3
                )
                p_value_axis_bounds = p_value_axis.get_position()
                p_value_label_artist = fig.text(
                    (p_value_axis_bounds.x0 + p_value_axis_bounds.x1) / 2,
                    p_value_axis_bounds.y0 - 28 / 72 / fig.get_figheight(),
                    "$-\\log_{10}(p_{\\mathrm{maxT}})$",
                    ha="center",
                    va="top",
                    fontsize=11,
                    fontweight="bold",
                )
                annotation_axis_label_artists.append(p_value_label_artist)
                for bar, row in zip(p_value_axis.patches, rows):
                    if row in permutation_significant_rows:
                        bar.set_facecolor("#2166ac")
            row_mean_axis_index = 1 if include_maxT_annotations else 0
            row_mean_axis = left_annotation.axes[row_group_index, row_mean_axis_index]
            row_mean_axis.set_xlim(45, 0)
            row_mean_axis.axvline(
                0,
                color="#333333",
                linewidth=1.2,
                zorder=20,
            )
            row_mean_axis.set_xticks([0, 15, 30, 45])
            row_mean_ticklabels = row_mean_axis.set_xticklabels(
                ["0", "15", "30", "45"], rotation=0, ha="center"
            )
            row_mean_ticklabels[0].set_ha("right")
            row_mean_ticklabels[-1].set_ha("left")
            row_mean_axis.tick_params(
                axis="x",
                bottom=True,
                labelbottom=True,
                length=5,
                width=1.2,
                labelsize=10,
                pad=3,
            )
            row_mean_axis_bounds = row_mean_axis.get_position()
            row_mean_label_artist = fig.text(
                (row_mean_axis_bounds.x0 + row_mean_axis_bounds.x1) / 2,
                row_mean_axis_bounds.y0 - 28 / 72 / fig.get_figheight(),
                "Row mean (%)",
                ha="center",
                va="top",
                fontsize=11,
                fontweight="bold",
            )
            annotation_axis_label_artists.append(row_mean_label_artist)
            for bar, row in zip(row_mean_axis.patches, rows):
                if row in best_rows:
                    bar.set_facecolor("#b2182b")
        for column_group_index, columns in enumerate(cluster_map.col_order):
            column_mean_axis = top_annotation.axes[-1, column_group_index]
            column_mean_axis.axhline(
                0,
                color="#333333",
                linewidth=1.2,
                zorder=20,
            )
            column_mean_axis.set_ylim(0, 45)
            column_mean_axis.set_yticks([0, 15, 30, 45])
            column_mean_axis.tick_params(
                axis="y",
                left=column_group_index == 0,
                labelleft=column_group_index == 0,
                length=5,
                width=1.2,
                labelsize=10,
                pad=2,
            )
            if column_group_index == 0:
                column_mean_axis_bounds = column_mean_axis.get_position()
                column_mean_label_artist = fig.text(
                    column_mean_axis_bounds.x0 - 0.035,
                    column_mean_axis_bounds.y0
                    + 0.58 * (column_mean_axis_bounds.y1 - column_mean_axis_bounds.y0),
                    "Column mean (%)",
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                )
                annotation_axis_label_artists.append(column_mean_label_artist)
            for bar, column in zip(column_mean_axis.patches, columns):
                if column in best_columns:
                    bar.set_facecolor("#b2182b")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        visible_axes_bounds = [
            axis.get_tightbbox(renderer)
            for axis in fig.axes
            if (
                axis.get_visible()
                and axis.get_tightbbox(renderer) is not None
            )
        ]
        content_left = min(bounds.x0 for bounds in visible_axes_bounds)
        content_right = max(bounds.x1 for bounds in visible_axes_bounds)
        content_center_x = (content_left + content_right) / (2 * fig.bbox.width)
        title_artist = fig.suptitle(
            "DCG significance by MONDO category",
            x=content_center_x,
            fontsize=19,
            fontweight="bold",
            y=0.99,
            va="top",
            linespacing=1.05,
        )
        heatmap_axes_bounds = [
            axis.get_position() for axis in cluster_map.heatmap_axes.flat
        ]
        legend_left = min(bounds.x0 for bounds in heatmap_axes_bounds)
        legend_span = max(bounds.x1 for bounds in heatmap_axes_bounds) - legend_left
        colorbar_axis = fig.add_axes([legend_left, 0.925, 0.12 * legend_span, 0.014])
        colorbar = fig.colorbar(
            cluster_map.heatmap_axes.flat[0].collections[0],
            cax=colorbar_axis,
            orientation="horizontal",
            ticks=[0, 50, 100],
        )
        colorbar.ax.tick_params(labelsize=9, width=1, length=3, pad=1)
        colorbar.ax.set_title(
            "% significant",
            fontsize=10,
            fontweight="bold",
            loc="left",
            pad=2,
        )
        top_legends = []
        for relative_x, title, colors, columns in [
            (0.14, "Target scope", annotation_colors["Target scope"], 1),
            (0.30, "Approval scope", annotation_colors["Approval scope"], 1),
            (0.44, "Module algorithm", annotation_colors["Module algorithm"], 2),
            (
                0.70,
                "Prioritization algorithm",
                annotation_colors["Prioritization algorithm"],
                2,
            ),
        ]:
            handles = [
                Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="none")
                for color in colors.values()
            ]
            legend = fig.legend(
                handles,
                colors.keys(),
                title=title,
                loc="upper left",
                bbox_to_anchor=(legend_left + relative_x * legend_span, 0.95),
                ncols=columns,
                frameon=False,
                borderaxespad=0,
                columnspacing=1.1,
                handlelength=0.8,
                handleheight=0.8,
                handletextpad=0.35,
                labelspacing=0.25,
                prop={"size": 8, "weight": "bold"},
                title_fontproperties={"size": 9, "weight": "bold"},
            )
            legend.set_alignment("left")
            top_legends.append(legend)
        fig.savefig(
            output_pdf,
            bbox_inches="tight",
            bbox_extra_artists=[
                colorbar.ax,
                *top_legends,
                title_artist,
                *annotation_axis_label_artists,
            ],
            pad_inches=0.08,
            dpi=250,
        )
        plt.close(fig)
    LOGGER.info("Saved clustered MONDO category PyComplexHeatmap to %s", output_pdf)


def write_mondo_category_significance_outputs(
    heat: pd.DataFrame,
    values_table: pd.DataFrame,
    categories: pd.DataFrame,
    permutation_tests: pd.DataFrame,
    output_dir: Path,
    minimum_category_size: int,
    complete_disease_count: int,
    permutation_count: int,
) -> None:
    """Write the long-form values and clustered category significance heatmap."""
    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    output_tsv = table_dir / "mondo_category_significance.tsv"
    values_table.to_csv(output_tsv, sep="\t", index=False)
    LOGGER.info("Saved MONDO category significance values to %s", output_tsv)
    permutation_output_tsv = table_dir / "mondo_category_permutation_tests.tsv"
    permutation_tests.to_csv(permutation_output_tsv, sep="\t", index=False)
    LOGGER.info("Saved MONDO category permutation tests to %s", permutation_output_tsv)
    plot_mondo_category_complex_heatmap(
        heat,
        categories,
        permutation_tests,
        output_dir / "mondo_category_significance_complex_heatmap.png",
        permutation_count,
    )
    plot_mondo_category_complex_heatmap(
        heat,
        categories,
        permutation_tests,
        output_dir / "mondo_category_significance_complex_heatmap_without_maxT.png",
        permutation_count,
        include_maxT_annotations=False,
    )


def plot_mondo_category_significance_heatmaps(
    df: pd.DataFrame,
    complete_disease_ids: pd.Index,
    relations_tsv: Path,
    disorder_csv: Path,
    plots_dir: Path,
    minimum_category_size: int,
    permutation_count: int,
    permutation_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build category membership once and write the clustered significance heatmap."""
    significance_matrix = build_mondo_significance_matrix(df, complete_disease_ids)
    analyzed_disease_ids = set(significance_matrix.index)
    membership, categories, unassigned_disease_ids, direct_root_count = (
        load_mondo_category_membership(
            relations_tsv,
            disorder_csv,
            analyzed_disease_ids,
            minimum_category_size,
        )
    )
    LOGGER.info(
        "MONDO category heatmap: %d complete-case diseases, %d direct roots, "
        "%d retained categories",
        len(analyzed_disease_ids),
        direct_root_count,
        len(categories),
    )
    if unassigned_disease_ids:
        LOGGER.warning(
            "%d analyzed diseases have no direct-human category: %s",
            len(unassigned_disease_ids),
            ", ".join(sorted(unassigned_disease_ids)),
        )

    heat, values_table = build_mondo_category_significance_table(
        significance_matrix,
        membership,
        categories,
    )
    permutation_tests = calculate_mondo_category_permutation_tests(
        significance_matrix,
        heat,
        membership,
        categories,
        permutation_count,
        permutation_seed,
    )
    output_dir = plots_dir / "significance_heatmaps" / "mondo_categories"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_mondo_category_significance_outputs(
        heat,
        values_table,
        categories,
        permutation_tests,
        output_dir,
        minimum_category_size,
        len(analyzed_disease_ids),
        permutation_count,
    )
    return heat, values_table, permutation_tests


def main() -> None:
    """Run multirun significance analysis and write plot outputs.

    Writes:
        Significance heatmap PDFs/TSVs and the scope-specific significance PDF.
    """
    sys.argv = [
        "run_multirun_prioritization_analysis.py",
        "--input-tsv", "../../../results/multirun_prioritization/multirun_prioritization.tsv",
        "--evaluable-output", "../../../results/multirun_prioritization/multirun_prioritization_evaluable.tsv.gz",
        "--plots-dir", "../../../plots/multirun_prioritization",
        "--mondo-hierarchy-relations-tsv", "../../../data/input/mondo_hierarchy_relations.tsv.gz",
        "--disorder-csv", "../../../data/nedrexDB_licensed/disorder.csv",
        "--mondo-permutations", "100000",
        "--mondo-permutation-seed", "42",
    ]
    args = parse_args()
    setup_logging(args.log_level)

    args.plots_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Plots directory: %s", args.plots_dir)

    results_df = load_multirun_results(args.input_tsv)
    log_category_levels(results_df)
    synthetic_reason_counts = results_df["synthetic_failure_reason"].dropna().value_counts()
    LOGGER.info(
        "Synthetic failure rows in merged input: %d/%d (%s)",
        int(synthetic_reason_counts.sum()),
        len(results_df),
        ", ".join(f"{reason}={count}" for reason, count in synthetic_reason_counts.items()),
    )
    evaluable_mask = results_df["true_drugs_left_count"] > 0
    excluded_count = int((~evaluable_mask).sum())
    LOGGER.info(
        "Excluding %d/%d rows with no true drugs left from DCG significance analysis",
        excluded_count,
        len(results_df),
    )

    inapplicable_mask = (
        (
            (results_df["drug_target_scope"] == "direct_targets_only")
            & (results_df["prioritization_algorithm"] == "network_proximity")
        )
        | (
            (results_df["drug_target_scope"] == "direct_and_indirect_targets")
            & (results_df["prioritization_algorithm"] == "degree")
        )
    )
    LOGGER.info(
        "Excluding %d/%d rows with inapplicable target-scope/prioritization combinations",
        int(inapplicable_mask.sum()),
        len(results_df),
    )
    evaluable_mask &= ~inapplicable_mask
    evaluable_mask &= results_df["module_algorithm"] != "robust_bias_aware"

    retained_synthetic_reason_counts = (
        results_df.loc[evaluable_mask, "synthetic_failure_reason"].dropna().value_counts()
    )
    LOGGER.info(
        "Final evaluable analysis set: %d/%d rows retained; %d retained rows are synthetic failures (%s)",
        int(evaluable_mask.sum()),
        len(results_df),
        int(retained_synthetic_reason_counts.sum()),
        ", ".join(
            f"{reason}={count}" for reason, count in retained_synthetic_reason_counts.items()
        ),
    )

    add_bh_significance(results_df, evaluable_mask, args.significance_level)
    add_average_precision_comparison_metrics(results_df, evaluable_mask)
    evaluable_results_df = results_df.loc[evaluable_mask]
    if args.evaluable_output is not None:
        args.evaluable_output.parent.mkdir(parents=True, exist_ok=True)
        evaluable_results_df.to_csv(
            args.evaluable_output,
            sep="\t",
            index=False,
            compression={"method": "gzip", "compresslevel": 9, "mtime": 0},
        )
        LOGGER.info("Wrote %d evaluable rows to %s", len(evaluable_results_df), args.evaluable_output)
    plot_multirun_spearman_correlation_heatmaps(evaluable_results_df, args.plots_dir)
    disease_method_matrix = prepare_disease_method_matrix(evaluable_results_df)

    all_diseases_significance_pct = plot_significance_heatmaps(evaluable_results_df, args.plots_dir)
    plot_scope_specific_significance_patterns(
        all_diseases_significance_pct,
        args.plots_dir / "significance_heatmaps" / "scope_specific_significance_patterns.pdf",
    )
    plot_scope_specific_significance_patterns(
        all_diseases_significance_pct,
        args.plots_dir / "significance_heatmaps" / "scope_specific_significance_patterns_lollipop.pdf",
        lollipop=True,
    )
    plot_scope_specific_significance_patterns(
        all_diseases_significance_pct,
        args.plots_dir / "significance_heatmaps" / "scope_specific_significance_patterns_seeds_only.pdf",
        seeds_only=True,
        show_group_labels=False,
    )
    plot_scope_specific_significance_patterns(
        all_diseases_significance_pct,
        args.plots_dir / "significance_heatmaps" / "scope_specific_significance_patterns_by_prioritization.pdf",
        prioritization_first=True,
    )
    plot_significance_rate_by_scope(
        evaluable_results_df,
        args.plots_dir / "significance_heatmaps" / "significance_rate_by_scope_boxplot.pdf",
    )
    plot_pooled_scope_p_value_distributions(
        evaluable_results_df,
        args.plots_dir / "significance_heatmaps" / "empirical_dcg_p_value_distribution_by_scope.pdf",
    )
    plot_mondo_category_significance_heatmaps(
        evaluable_results_df,
        disease_method_matrix.index,
        args.mondo_hierarchy_relations_tsv,
        args.disorder_csv,
        args.plots_dir,
        args.mondo_category_min_size,
        args.mondo_permutations,
        args.mondo_permutation_seed,
    )

    disease_strata = [
        ("cancer", "Cancer", evaluable_results_df["is_cancer"].fillna(False)),
        (
            "autoimmune_disease",
            "Autoimmune disease",
            evaluable_results_df["is_autoimmune_disease"].fillna(False),
        ),
        (
            "monogenic_proxy",
            "Monogenic proxy (one input seed)",
            pd.to_numeric(evaluable_results_df["seeds"], errors="coerce").eq(1),
        ),
    ]
    for stratum_name, stratum_label, stratum_mask in disease_strata:
        stratum_df = evaluable_results_df.loc[stratum_mask]
        LOGGER.info(
            "%s stratum: %d rows across %d diseases",
            stratum_label,
            len(stratum_df),
            stratum_df["disease_id"].nunique(),
        )
        plot_significance_heatmaps(
            stratum_df,
            args.plots_dir / "disease_strata" / stratum_name,
            disease_stratum_label=stratum_label,
        )

    # AP analysis
    plot_average_precision_win_rate_heatmap(evaluable_results_df, args.plots_dir)
    plot_median_ratio_to_best_average_precision_heatmap(evaluable_results_df, args.plots_dir)
    plot_median_ap_log2_lift_heatmap(evaluable_results_df, args.plots_dir)
    plot_median_ap_normalized_gain_heatmap(evaluable_results_df, args.plots_dir)
    plot_multirun_prioritization_distributions(evaluable_results_df, args.plots_dir)

    disease_method_column_metadata = prepare_disease_method_column_metadata(disease_method_matrix)
    disease_method_row_metadata = prepare_disease_method_row_metadata(evaluable_results_df, disease_method_matrix)
    plot_disease_method_pycomplex_heatmap(
        disease_method_matrix,
        disease_method_column_metadata,
        disease_method_row_metadata,
        args.plots_dir / "disease_method_heatmaps" / "disease_method_neglog10_empirical_dcg_p_value_heatmap.png",
    )

if __name__ == "__main__":
    main()
