#!/usr/bin/env python3
"""Plot true-drug positions across single-disease drug rankings."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from prioritization_plot_constants import (
    APPROVAL_SCOPE_LABELS,
    BASE_MD,
    MODULE_LABELS,
    PRIORITIZATION_LABELS,
    PRIORITIZATION_ORDER,
    TARGET_SCOPE_LABELS,
)


LOGGER = logging.getLogger(__name__)

PLOT_MODULE_ORDER = ["no_tool", "diamond", "domino", "robust", "robust_bias_aware", "rwr"]

RANKING_SUBDIRS = {
    "offline_gt": Path("drug_prioritization/offline/graphtool"),
    "offline_netmedpy": Path("drug_prioritization/offline/netmedpy"),
}
DRUG_APPROVAL_SCOPE = "approved_only"
DRUG_TARGET_SCOPE = "direct_targets_only"
APPROVAL_SCOPE_FILENAME_PARTS = {
    "approved_only": "approved",
    "all_drugs": "nonapproved",
}
TARGET_SCOPE_FILENAME_PARTS = {
    "direct_targets_only": "direct",
    "direct_and_indirect_targets": "indirect",
}
TARGET_SCOPE_DESCRIPTIVE_LABELS = {
    "direct_targets_only": "Direct targets only",
    "direct_and_indirect_targets": "Direct and indirect targets",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Plot true-drug positions across drug rankings for one disease.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--evaluation-tsv",
        required=True,
        type=Path,
        help="Merged multirun prioritization evaluation TSV.",
    )
    parser.add_argument(
        "--disease-id",
        help="Disease ID to plot, for example mondo.0000004.",
    )
    parser.add_argument(
        "--disease-ids",
        nargs="+",
        help="One or more disease IDs to plot as aligned panels.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where the PDF will be written.",
    )
    parser.add_argument(
        "--drug-approval-scope",
        default=DRUG_APPROVAL_SCOPE,
        choices=sorted(APPROVAL_SCOPE_LABELS),
        help="Drug approval scope to plot.",
    )
    parser.add_argument(
        "--drug-target-scope",
        default=DRUG_TARGET_SCOPE,
        choices=sorted(TARGET_SCOPE_LABELS),
        help="Drug target scope to plot.",
    )
    parser.add_argument(
        "--facet-order",
        choices=["amim-pa", "pa-amim"],
        default="amim-pa",
        help="Which method family is grouped first on the y-axis.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level.",
    )
    args = parser.parse_args()
    if bool(args.disease_id) == bool(args.disease_ids):
        parser.error("provide exactly one of --disease-id or --disease-ids")
    args.disease_ids = args.disease_ids or [args.disease_id]
    return args


def setup_logging(log_level: str) -> None:
    """Configure root logging.

    Args:
        log_level: Logging level name.

    Returns:
        None.
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def load_evaluation_rows(evaluation_tsv: Path, disease_ids: list[str]) -> pd.DataFrame:
    """Load merged evaluation rows for the requested diseases.

    Args:
        evaluation_tsv: Merged multirun prioritization TSV.
        disease_ids: Disease identifiers to select, in panel order.

    Returns:
        Evaluation rows for the requested disease.
    """
    LOGGER.info("Reading %s", evaluation_tsv)
    df = pd.read_csv(evaluation_tsv, sep="\t")
    LOGGER.info("Loaded %d evaluation rows", len(df))

    df = df[df["disease_id"].isin(disease_ids)].copy()
    found = set(df["disease_id"].astype(str))
    missing = [disease_id for disease_id in disease_ids if disease_id not in found]
    if missing:
        raise ValueError(f"No evaluation rows found for disease_id(s): {', '.join(missing)}")

    order = {disease_id: index for index, disease_id in enumerate(disease_ids)}
    df["_panel_order"] = df["disease_id"].astype(str).map(order)
    df = df.sort_values("_panel_order").drop(columns="_panel_order")
    LOGGER.info("Selected %d rows for %d diseases", len(df), len(disease_ids))
    return df


def is_applicable_row(row: pd.Series) -> bool:
    """Return whether a row is a meaningful target-scope/prioritization pair.

    Args:
        row: Evaluation row.

    Returns:
        True if the row should be considered for plotting.
    """
    target_scope = str(row["drug_target_scope"])
    prioritization = str(row["prioritization_algorithm"])
    if target_scope == "direct_targets_only" and prioritization == "network_proximity":
        return False
    if target_scope == "direct_and_indirect_targets" and prioritization == "degree":
        return False
    return True


def ranking_path_for_row(row: pd.Series) -> Path | None:
    """Resolve the ranking CSV path for an evaluation row.

    Args:
        row: Evaluation row.

    Returns:
        Path to the ranking CSV, or None for unsupported prioritization sources.
    """
    source = str(row["prioritization_source"])
    subdir = RANKING_SUBDIRS.get(source)
    if subdir is None:
        LOGGER.warning("Skipping unsupported prioritization_source=%s for %s", source, row["sample_raw"])
        return None
    return Path(str(row["result_root"])) / subdir / f"{row['sample_raw']}.csv"


def parse_true_drug_ranks(value: object) -> list[int]:
    """Parse true-drug ranks from validation JSON.

    Args:
        value: JSON string from the true_drug_ranks_json column.

    Returns:
        Sorted non-null true-drug ranks.
    """
    if pd.isna(value):
        return []
    records = json.loads(str(value))
    ranks = []
    for record in records:
        rank = record.get("rank")
        if rank is None or pd.isna(rank):
            continue
        ranks.append(int(rank))
    return sorted(ranks)


def load_ranking_scores(path: Path) -> tuple[np.ndarray, int | None]:
    """Load display-normalized ranking scores from a prioritization CSV.

    Args:
        path: Ranking CSV path.

    Returns:
        Scores sorted by descending score and drug ID tie-breaker, plus the
        first 1-based rank where a raw zero-score tail begins.
    """
    ranking = pd.read_csv(path)
    required_columns = {"drugId", "score"}
    missing_columns = required_columns - set(ranking.columns)
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {sorted(missing_columns)}")

    if "isResult" in ranking.columns:
        is_result = ranking["isResult"].astype(str).str.lower().isin(["true", "1"])
        ranking = ranking.loc[is_result]

    ranking = ranking[["drugId", "score"]].assign(
        score=lambda frame: pd.to_numeric(frame["score"], errors="coerce").fillna(0.0),
        drugId=lambda frame: frame["drugId"].astype(str),
    )
    ranking = ranking.sort_values(["score", "drugId"], ascending=[False, True])
    raw_scores = ranking["score"].to_numpy(dtype=float)
    if len(raw_scores) == 0:
        return raw_scores, None

    zero_positions = np.flatnonzero(raw_scores == 0.0)
    first_zero_rank = None
    if len(zero_positions) and zero_positions[0] > 0 and np.all(raw_scores[zero_positions[0]:] == 0.0):
        first_zero_rank = int(zero_positions[0] + 1)

    score_min = np.nanmin(raw_scores)
    score_max = np.nanmax(raw_scores)
    if score_max <= score_min:
        return np.zeros_like(raw_scores, dtype=float), first_zero_rank
    display_scores = (raw_scores - score_min) / (score_max - score_min)
    return display_scores.clip(min=0.0, max=1.0), first_zero_rank


def method_sort_key(row: pd.Series) -> tuple[int, int, str, str]:
    """Build the display sort key for one method row.

    Args:
        row: Evaluation row or row-like object with module and prioritization algorithm columns.

    Returns:
        Sort key using configured module and prioritization order.
    """
    module = str(row["module_algorithm"])
    prioritization = str(row["prioritization_algorithm"])
    module_index = PLOT_MODULE_ORDER.index(module) if module in PLOT_MODULE_ORDER else len(PLOT_MODULE_ORDER)
    prioritization_index = (
        PRIORITIZATION_ORDER.index(prioritization)
        if prioritization in PRIORITIZATION_ORDER
        else len(PRIORITIZATION_ORDER)
    )
    return module_index, prioritization_index, module, prioritization


def format_p_value(value: object) -> str:
    """Format a DCG p-value for row annotation.

    Args:
        value: Numeric p-value.

    Returns:
        Compact p-value label.
    """
    if pd.isna(value):
        return "p=NA"
    value = float(value)
    if value < 0.001:
        return f"p={value:.1e}"
    return f"p={value:.3f}"


def collect_plot_rows(evaluation_df: pd.DataFrame, facet_order: str = "amim-pa") -> list[dict[str, object]]:
    """Load ranking scores and true-drug ranks for plotting.

    Args:
        evaluation_df: Selected evaluation rows for one disease and run/scope.

    Returns:
        Plot row dictionaries sorted by display order.
    """
    plot_rows = []
    for _, row in evaluation_df.iterrows():
        ranking_path = ranking_path_for_row(row)
        if ranking_path is None:
            continue
        if not ranking_path.exists():
            LOGGER.warning("Skipping missing ranking file: %s", ranking_path)
            continue

        LOGGER.info("Loading ranking file: %s", ranking_path)
        scores, first_zero_rank = load_ranking_scores(ranking_path)
        if len(scores) == 0:
            LOGGER.warning("Skipping empty ranking file: %s", ranking_path)
            continue

        plot_rows.append(
            {
                "module_algorithm": str(row["module_algorithm"]),
                "prioritization_algorithm": str(row["prioritization_algorithm"]),
                "sample_raw": str(row["sample_raw"]),
                "scores": scores,
                "first_zero_rank": first_zero_rank,
                "true_ranks": parse_true_drug_ranks(row.get("true_drug_ranks_json")),
                "p_value": row.get("empirical_DCG_based_p_value"),
            }
        )

    if facet_order == "amim-pa":
        plot_rows.sort(
            key=lambda item: method_sort_key(
                pd.Series(
                    {
                        "module_algorithm": item["module_algorithm"],
                        "prioritization_algorithm": item["prioritization_algorithm"],
                    }
                )
            )
        )
    else:
        plot_rows.sort(
            key=lambda item: (
                PRIORITIZATION_ORDER.index(item["prioritization_algorithm"])
                if item["prioritization_algorithm"] in PRIORITIZATION_ORDER
                else len(PRIORITIZATION_ORDER),
                *method_sort_key(
                    pd.Series(
                        {
                            "module_algorithm": item["module_algorithm"],
                            "prioritization_algorithm": item["prioritization_algorithm"],
                        }
                    )
                )[:1],
            )
        )
    return plot_rows


def score_matrix(plot_rows: list[dict[str, object]], max_rank: int | None = None) -> np.ndarray:
    """Build the score matrix shown as row strips.

    Args:
        plot_rows: Plot row dictionaries with score arrays.

    Returns:
        Matrix of scores padded with NaN beyond each ranking length.
    """
    if max_rank is None:
        max_rank = max(
            max(len(row["scores"]), max(row["true_ranks"], default=0))
            for row in plot_rows
        )
    values = np.full((len(plot_rows), max_rank), np.nan)
    for row_index, row in enumerate(plot_rows):
        scores = row["scores"]
        values[row_index, : len(scores)] = scores
    return values


def label_for(value: str, labels: dict[str, str]) -> str:
    """Return a display label for an internal value.

    Args:
        value: Internal value.
        labels: Mapping from internal values to display labels.

    Returns:
        Configured label or title-cased fallback.
    """
    return labels.get(value, value.replace("_", " ").title())


def plot_single_page(
    output_pdf: Path,
    disease_data: list[tuple[str, str, pd.DataFrame, list[dict[str, object]]]],
    facet_order: str,
) -> None:
    """Write one aligned ranking panel per disease on a shared score scale.

    Args:
        output_pdf: Output PDF path.
        disease_data: Disease ID, name, selected rows, and loaded plot rows for each panel.
        facet_order: Display grouping order for AMIMs and PAs.

    Returns:
        None.
    """
    reference_rows = disease_data[0][3]
    row_keys = [(row["module_algorithm"], row["prioritization_algorithm"]) for row in reference_rows]
    for disease_id, _, _, rows in disease_data[1:]:
        current_keys = [(row["module_algorithm"], row["prioritization_algorithm"]) for row in rows]
        if current_keys != row_keys:
            raise ValueError(f"Disease {disease_id} does not have the same applicable method rows as the first panel")
    max_rank = max(
        max(max(len(row["scores"]), max(row["true_ranks"], default=0)) for row in rows)
        for _, _, _, rows in disease_data
    )
    fig_height = max(7.2, len(reference_rows) * 0.30 + 1.8)
    fig_width = 34.0
    fig, axes = plt.subplots(
        1,
        len(disease_data),
        figsize=(fig_width, fig_height),
        sharey=True,
        gridspec_kw={"width_ratios": [1] * len(disease_data)},
    )
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("cividis").copy()
    cmap.set_bad("#f2f2f2")
    images = []
    for panel_index, (_, disease_name, _, plot_rows) in enumerate(disease_data):
        ax = axes[panel_index]
        values = score_matrix(plot_rows, max_rank=max_rank)
        image = ax.imshow(values, aspect="auto", vmin=0.0, vmax=1.0, cmap=cmap, interpolation="nearest")
        images.append(image)
        ax.set_xlim(-25.5, max_rank + 24.5)
        ax.set_ylim(len(plot_rows) - 0.5, -0.5)
        ax.set_title(disease_name, fontsize=19, fontweight="semibold", pad=15)
        ax.set_xlabel("Drug rank", fontsize=17, labelpad=9)
        tick_step = next(
            step
            for step in (50, 100, 200, 250, 500, 1000, 2000, 5000)
            if 1 + (max_rank - 1) // step <= 6
        )
        tick_ranks = [1, *range(tick_step, max_rank, tick_step)]
        if max_rank not in tick_ranks:
            if len(tick_ranks) > 1 and max_rank - tick_ranks[-1] < tick_step / 2:
                tick_ranks.pop()
            tick_ranks.append(max_rank)
        ax.set_xticks([rank - 1 for rank in tick_ranks])
        ax.set_xticklabels([f"{rank:,}" for rank in tick_ranks])
        ax.tick_params(axis="x", labelsize=14, pad=6)
        ax.set_yticks(np.arange(len(plot_rows)))
        if panel_index == 0:
            if facet_order == "amim-pa":
                row_labels = [label_for(str(row["prioritization_algorithm"]), PRIORITIZATION_LABELS) for row in plot_rows]
                group_values = [str(row["module_algorithm"]) for row in plot_rows]
                group_labels = MODULE_LABELS
            else:
                row_labels = [
                    "ROBUST-BA" if row["module_algorithm"] == "robust_bias_aware"
                    else label_for(str(row["module_algorithm"]), MODULE_LABELS)
                    for row in plot_rows
                ]
                group_values = [str(row["prioritization_algorithm"]) for row in plot_rows]
                group_labels = PRIORITIZATION_LABELS
            ax.set_yticklabels(row_labels, fontsize=16)
            ax.tick_params(axis="y", length=0, pad=8)
            for group in dict.fromkeys(group_values):
                positions = [index for index, value in enumerate(group_values) if value == group]
                group_label = label_for(group, group_labels)
                if facet_order == "amim-pa" and group == "robust_bias_aware":
                    group_label = "ROBUST-BA"
                ax.text(
                    -0.23, float(np.mean(positions)), group_label,
                    ha="right", va="center", transform=ax.get_yaxis_transform(),
                    fontsize=16, fontweight="bold", clip_on=False,
                )
                if max(positions) < len(plot_rows) - 1:
                    ax.axhline(max(positions) + 0.5, color="white", linewidth=2.0, zorder=4)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)

        text_transform = blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(1.04, -0.82, "DCG p-value", transform=text_transform,
                ha="left", va="bottom", fontsize=13, clip_on=False)
        for row_index, row in enumerate(plot_rows):
            first_zero_rank = row["first_zero_rank"]
            if first_zero_rank is not None:
                ax.vlines(first_zero_rank - 1.5, row_index - 0.5, row_index + 0.5,
                          color="#ffffff", linewidth=3.0, linestyles=(0, (2.5, 1.5)), zorder=2)
                ax.vlines(first_zero_rank - 1.5, row_index - 0.5, row_index + 0.5,
                          color="#4d4d4d", linewidth=1.4, linestyles=(0, (2.5, 1.5)), zorder=3)
            for rank in row["true_ranks"]:
                ax.vlines(rank - 1, row_index - 0.25, row_index + 0.25,
                          color="white", linewidth=3.0, zorder=3)
                ax.vlines(rank - 1, row_index - 0.25, row_index + 0.25,
                          color="#d01c8b", linewidth=1.4, zorder=4)
            ax.text(1.04, row_index, format_p_value(row["p_value"]),
                    transform=text_transform, ha="left", va="center", fontsize=15, clip_on=False)
    fig.legend(
        handles=[Line2D([], [], color="#d01c8b", marker="|", linestyle="None",
                        markersize=20, markeredgewidth=1.8, label="Indicated drugs")],
        loc="lower center", bbox_to_anchor=(0.52, 0.005), frameon=False,
        fontsize=14, handlelength=1.0,
    )
    fig.subplots_adjust(left=0.11, right=0.90, top=0.89, bottom=0.18, wspace=0.25)
    colorbar_ax = fig.add_axes([0.98, 0.19, 0.012, 0.64])
    colorbar = fig.colorbar(images[0], cax=colorbar_ax)
    colorbar.set_label("Min–max score within ranking (low to high)", fontsize=16, labelpad=6)
    colorbar.ax.tick_params(labelsize=14)
    fig.canvas.draw()
    fig.savefig(output_pdf, metadata=BASE_MD, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def write_plot(
    evaluation_df: pd.DataFrame,
    disease_ids: list[str],
    output_dir: Path,
    drug_approval_scope: str,
    drug_target_scope: str,
    facet_order: str,
) -> Path:
    """Create ranking plot PDF for one or more diseases.

    Args:
        evaluation_df: Evaluation rows for one disease.
        disease_ids: Disease identifiers in desired panel order.
        output_dir: Directory where the PDF should be written.
        drug_approval_scope: Drug approval scope to plot.
        drug_target_scope: Drug target scope to plot.
        facet_order: Display grouping order for AMIMs and PAs.

    Returns:
        Output PDF path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    target_part = TARGET_SCOPE_FILENAME_PARTS[drug_target_scope]
    approval_part = APPROVAL_SCOPE_FILENAME_PARTS[drug_approval_scope]
    scope_label = f"{target_part}_{approval_part}"
    output_stem = disease_ids[0] if len(disease_ids) == 1 else "combined_disease_cases"
    output_pdf = output_dir / f"{output_stem}.{scope_label}.drug_ranking_deep_dive.pdf"
    disease_data = []
    for disease_id in disease_ids:
        disease_df = evaluation_df[evaluation_df["disease_id"] == disease_id]
        disease_name = str(disease_df["disease_name"].iloc[0])
        selected_df = disease_df[
            (disease_df["drug_approval_scope"] == drug_approval_scope)
            & (disease_df["drug_target_scope"] == drug_target_scope)
            & disease_df.apply(is_applicable_row, axis=1)
        ]
        LOGGER.info("Selected %d rows for %s and %s", len(selected_df), disease_id, disease_name)
        plot_rows = collect_plot_rows(selected_df, facet_order=facet_order)
        if not plot_rows:
            raise ValueError(f"No ranking files could be loaded for disease_id={disease_id!r}")
        disease_data.append((disease_id, disease_name, selected_df, plot_rows))

    plot_single_page(output_pdf, disease_data, facet_order)
    LOGGER.info("Saved plot to %s", output_pdf)
    return output_pdf


def main() -> None:
    """Run the single-disease ranking plot script.

    Returns:
        None.
    """
    if len(sys.argv) == 1:
        sys.argv = [
            "plot_single_disease_drug_rankings.py",
            "--evaluation-tsv", "../../../results/multirun_prioritization/multirun_prioritization.tsv",
            "--disease-ids", "mondo.0000190", "mondo.0005306", "mondo.0005972",
            "--output-dir", "../../../plots/multirun_prioritization/single_disease_rankings",
            "--drug-approval-scope", DRUG_APPROVAL_SCOPE,
            "--drug-target-scope", "direct_and_indirect_targets",
        ]
    args = parse_args()
    setup_logging(args.log_level)
    disease_df = load_evaluation_rows(args.evaluation_tsv, args.disease_ids)
    write_plot(
        disease_df,
        args.disease_ids,
        args.output_dir,
        args.drug_approval_scope,
        args.drug_target_scope,
        args.facet_order,
    )


if __name__ == "__main__":
    main()
