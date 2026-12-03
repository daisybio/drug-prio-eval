#!/usr/bin/env python3
"""Plot rank metrics against target count and export named top-k tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from adjustText import adjust_text
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedFormatter, FixedLocator

from drug_ranking_io import REPO_ROOT, RECURRENCE_DIR


SCOPES = [
    ("direct", "approved_only"),
    ("direct", "all_drugs"),
    ("indirect", "approved_only"),
    ("indirect", "all_drugs"),
]
DENOMINATOR = 17_532


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pooled",
        type=Path,
        default=RECURRENCE_DIR / "recurrence_pooled.tsv",
    )
    parser.add_argument(
        "--by-method",
        type=Path,
        default=RECURRENCE_DIR / "recurrence_by_method.tsv",
        help="Method-level result, checked to ensure it remains available for inspection.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "plots/multirun_prioritization/drug_rank_recurrence",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--table-size", type=int, default=10)
    return parser.parse_args()


def validate_recurrence_inputs(pooled: pd.DataFrame, by_method_path: Path) -> None:
    if not by_method_path.exists():
        raise FileNotFoundError(f"Method-level output is missing: {by_method_path}")
    needed = {
        "target_scope", "approval_scope", "drug_id", "drug_name", "rankings_present",
        "rankings_available", "inclusion_rate", "top_k_count", "top_k_rate_all_rankings",
        "mean_rank_when_present", "median_of_method_medians_including_missing",
        "global_target_count", "true_disease_count",
    }
    missing = needed - set(pooled.columns)
    if missing:
        raise ValueError(f"Pooled result is missing columns: {sorted(missing)}")
    observed_scopes = set(
        map(tuple, pooled[["target_scope", "approval_scope"]].drop_duplicates().values)
    )
    if observed_scopes != set(SCOPES):
        raise ValueError(f"Expected four scope combinations, found: {sorted(observed_scopes)}")
    counts = pooled.groupby(["target_scope", "approval_scope"])["rankings_available"].nunique()
    denominators = pooled.groupby(["target_scope", "approval_scope"])["rankings_available"].first()
    if not (counts == 1).all() or not (denominators == DENOMINATOR).all():
        raise ValueError(f"Expected {DENOMINATOR:,} ranking rows per scope")


def write_named_top_k_table(
    pooled: pd.DataFrame,
    output: Path,
    top_k: int,
    table_size: int,
) -> None:
    selected = []
    for scope, approval in SCOPES:
        group = pooled.loc[
            (pooled["target_scope"] == scope) & (pooled["approval_scope"] == approval)
        ].sort_values(
            ["top_k_count", "rankings_present", "median_of_method_medians_including_missing", "drug_name"],
            ascending=[False, False, True, True],
            na_position="last",
        ).head(table_size).copy()
        group.insert(2, "rank_in_scope", range(1, len(group) + 1))
        group["top_k_rate_percent"] = 100 * group["top_k_count"] / group["rankings_available"]
        group["median_rank_note"] = (
            "median of method-specific medians; missing rankings count after ranked drugs"
        )
        group["top_k"] = top_k
        selected.append(group[[
            "target_scope", "approval_scope", "rank_in_scope", "drug_id", "drug_name",
            "top_k_count", "rankings_available", "top_k_rate_percent", "rankings_present",
            "inclusion_rate", "mean_rank_when_present",
            "median_of_method_medians_including_missing", "median_rank_note",
            "global_target_count", "true_disease_count", "top_k",
        ]])
    pd.concat(selected, ignore_index=True).to_csv(output, sep="\t", index=False)


def plot_recurrence_metrics(pooled: pd.DataFrame, pdf_path: Path, png_path: Path) -> None:
    metrics = [
        (
            "top_k_rate_all_rankings",
            "Top-10 recurrence (%)",
            100,
            (0, 50),
            [0, 10, 20, 30, 40, 50],
        ),
        (
            "mean_rank_when_present",
            "Mean rank when present",
            1,
            (10, 10_000),
            [10, 100, 1_000, 10_000],
        ),
        (
            "median_of_method_medians_including_missing",
            "Median of method medians\n(missing ranks last)",
            1,
            (10, 10_000),
            [10, 100, 1_000, 10_000],
        ),
    ]
    target_ticks = [0.5, 1, 10, 100, 1_000, 10_000]
    target_tick_labels = ["0", "1", "10", "100", "1,000", "10,000"]
    disease_values = pooled["true_disease_count"].fillna(0).astype(int) + 1
    color_norm = LogNorm(vmin=1, vmax=max(2, int(disease_values.max())))
    disease_ticks = [tick for tick in [1, 2, 11, 101] if tick <= disease_values.max()]
    disease_labels = [str(tick - 1) for tick in disease_ticks]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), constrained_layout=True, squeeze=False)
    scatter = None
    labels_by_axis = []
    for row, (column, label, scale, y_limits, y_ticks) in enumerate(metrics):
        for col, (scope, approval) in enumerate(SCOPES):
            ax = axes[row, col]
            group = pooled.loc[
                (pooled["target_scope"] == scope) & (pooled["approval_scope"] == approval)
            ].dropna(subset=[column])
            target_count = group["global_target_count"].astype(float)
            x = target_count.where(target_count > 0, 0.5)
            y = group[column].astype(float) * scale
            colors = group["true_disease_count"].fillna(0).astype(int) + 1
            scatter = ax.scatter(
                x, y, c=colors, cmap="viridis", norm=color_norm,
                s=11, alpha=0.55, linewidths=0, rasterized=True,
            )
            ax.set_xscale("log")
            ax.set_yscale("log" if row else "linear")
            ax.set_xlim(0.4, 10_000)
            ax.set_ylim(*y_limits)
            ax.xaxis.set_major_locator(FixedLocator(target_ticks))
            ax.xaxis.set_major_formatter(FixedFormatter(target_tick_labels))
            ax.yaxis.set_major_locator(FixedLocator(y_ticks))
            if row:
                ax.yaxis.set_major_formatter(FixedFormatter([f"{tick:,}" for tick in y_ticks]))
            else:
                ax.yaxis.set_major_formatter(FixedFormatter([str(tick) for tick in y_ticks]))
            ax.set_title(f"{scope.title()} · {approval.replace('_', ' ').title()}")
            ax.set_xlabel("Global target count")
            if col == 0:
                ax.set_ylabel(label)
            ax.grid(True, which="major", color="#dddddd", linewidth=0.6)
            ax.text(
                0.98,
                0.03,
                f"n = {len(group):,}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                color="#444444",
            )
            ascending = row > 0
            top_drugs = group.sort_values(column, ascending=ascending, na_position="last").head(5)
            labels = []
            for drug in top_drugs.itertuples(index=False):
                drug_x = drug.global_target_count if drug.global_target_count > 0 else 0.5
                drug_y = getattr(drug, column) * scale
                drug_name = drug.drug_name if pd.notna(drug.drug_name) and drug.drug_name else drug.drug_id
                labels.append(ax.text(drug_x, drug_y, drug_name, fontsize=6, color="#222222"))
            if labels:
                labels_by_axis.append((ax, labels))
    if scatter is not None:
        colorbar = fig.colorbar(scatter, ax=axes, shrink=0.82, pad=0.02, ticks=disease_ticks)
        colorbar.ax.set_yticklabels(disease_labels)
        colorbar.set_label("Distinct evaluated diseases with a true-drug annotation (log scale)")
    fig.suptitle("Drug ranking metrics by target count and disease annotations", fontsize=15)
    for ax, labels in labels_by_axis:
        adjust_text(
            labels,
            ax=ax,
            force_text=(0.5, 0.8),
            force_points=(0.3, 0.5),
            expand=(1.4, 1.6),
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.45},
            iter_lim=300,
        )
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.top_k < 1 or args.table_size < 1:
        raise ValueError("--top-k and --table-size must be positive")
    pooled = pd.read_csv(args.pooled, sep="\t")
    validate_recurrence_inputs(pooled, args.by_method)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.pooled.with_name("recurrence_top10_named.tsv")
    if args.top_k != 10:
        table_path = table_path.with_name(f"recurrence_top{args.top_k}_named.tsv")
    write_named_top_k_table(pooled, table_path, args.top_k, args.table_size)
    pdf_path = args.output_dir / "drug_rank_metrics_vs_target_count_by_scope.pdf"
    png_path = args.output_dir / "drug_rank_metrics_vs_target_count_by_scope.png"
    plot_recurrence_metrics(pooled, pdf_path, png_path)
    print(f"Wrote {pdf_path}, {png_path}, and {table_path}")


if __name__ == "__main__":
    main()
