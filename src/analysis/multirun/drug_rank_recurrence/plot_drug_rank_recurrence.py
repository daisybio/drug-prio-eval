#!/usr/bin/env python3
"""Plot top-k recurrence by prioritization method and export the pooled top-k table."""

from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LogNorm

from drug_ranking_io import RECURRENCE_DIR, REPO_ROOT, VALID_RANKERS


SCOPES = [
    ("direct", "approved_only"),
    ("direct", "all_drugs"),
    ("indirect", "approved_only"),
    ("indirect", "all_drugs"),
]
METHODS = [
    ("degree", "Degree"),
    ("harmonic_centrality", "Harmonic"),
    ("trustrank", "TrustRank"),
    ("network_proximity", "Proximity"),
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
        help="Recurrence counts by module and prioritization method.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "plots/multirun_prioritization/drug_rank_recurrence",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--table-size", type=int, default=10)
    return parser.parse_args()


def validate_recurrence_inputs(pooled: pd.DataFrame, by_method: pd.DataFrame, top_k: int) -> None:
    if not by_method["top_k"].eq(top_k).all() or not pooled["top_k"].eq(top_k).all():
        raise ValueError(f"Both recurrence tables must contain top-{top_k} counts")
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


def recurrence_by_ranker(by_method: pd.DataFrame) -> pd.DataFrame:
    # Module strategies cover different numbers of rankings, so pool counts before dividing.
    drugs = by_method.groupby(
        ["prioritization_algorithm", "target_scope", "approval_scope", "drug_id"], as_index=False
    ).agg(
        top_k_count=("top_k_count", "sum"),
        rankings_available=("rankings_available", "sum"),
        drug_name=("drug_name", "first"),
        global_target_count=("global_target_count", "first"),
        true_disease_count=("true_disease_count", "first"),
    )
    drugs["recurrence_pct"] = 100 * drugs["top_k_count"] / drugs["rankings_available"]
    return drugs


def plot_recurrence_metrics(drugs: pd.DataFrame, pdf_path: Path, png_path: Path, top_k: int) -> None:
    panels = drugs.groupby(["prioritization_algorithm", "target_scope", "approval_scope"])
    target_ticks = [0.5, 1, 10, 100, 1_000]
    target_tick_labels = ["0", "1", "10", "100", "1,000"]
    disease_values = drugs["true_disease_count"].fillna(0).astype(int) + 1
    color_norm = LogNorm(vmin=1, vmax=max(2, int(disease_values.max())))
    disease_ticks = [tick for tick in [1, 2, 11, 101] if tick <= disease_values.max()]
    disease_labels = [str(tick - 1) for tick in disease_ticks]
    fig, axes = plt.subplots(len(METHODS), len(SCOPES), figsize=(16, 10), layout="constrained")
    fig.supxlabel("Global target count", fontsize=13)
    fig.supylabel(f"Top-{top_k} recurrence (%)", fontsize=13)
    y_max = 80 if drugs["recurrence_pct"].max() <= 80 else 100
    for row, (method, label) in enumerate(METHODS):
        axes[row, 0].text(
            -0.16, 0.5, label, transform=axes[row, 0].transAxes,
            rotation=90, ha="center", va="center", fontsize=12, weight="bold",
        )
        for col, (scope, approval) in enumerate(SCOPES):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(f"{scope.title()} · {approval.replace('_', ' ').title()}", weight="bold", pad=10)
            if method not in VALID_RANKERS[scope]:
                ax.set_axis_off()
                continue
            group = panels.get_group((method, scope, approval))
            # Place zero targets at the tick just left of 1 on the log axis.
            x = group["global_target_count"].astype(float).clip(lower=0.5)
            colors = group["true_disease_count"].fillna(0).astype(int) + 1
            scatter = ax.scatter(
                x, group["recurrence_pct"], c=colors, cmap="viridis", norm=color_norm,
                s=11, alpha=0.55, linewidths=0, rasterized=True,
            )
            ax.set_xscale("log")
            ax.set_xlim(0.4, 1_000)
            ax.set_ylim(-1.5, y_max)
            ax.set_xticks(target_ticks, target_tick_labels)
            ax.set_yticks(range(0, y_max + 1, 20))
            ax.set_axisbelow(True)
            ax.grid(True, which="major", color="#dddddd", linewidth=0.6)
            ax.text(0.03, 0.10, f"n = {len(group):,}", transform=ax.transAxes, fontsize=9, color="#444444")
            # Keep labels in recurrence order, clear of the dense cluster at the bottom.
            top_drugs = group.nlargest(5, "recurrence_pct")
            for i, drug in enumerate(top_drugs.itertuples()):
                drug_name = drug.drug_name if pd.notna(drug.drug_name) and drug.drug_name else drug.drug_id
                ax.annotate(
                    fill(drug_name, width=21), xy=(x.at[drug.Index], drug.recurrence_pct),
                    xytext=(0.44, 0.91 - 0.15 * i), textcoords="axes fraction",
                    ha="right", va="center", fontsize=8.5, color="#222222",
                    arrowprops={"arrowstyle": "-", "relpos": (1, 0.5), "color": "#888888", "lw": 0.6},
                )
    colorbar = fig.colorbar(scatter, ax=axes, shrink=0.82, pad=0.02, ticks=disease_ticks)
    colorbar.ax.set_yticklabels(disease_labels)
    colorbar.set_label("Distinct evaluated diseases with a true-drug annotation (log scale)")
    fig.savefig(pdf_path, dpi=220, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.top_k < 1 or args.table_size < 1:
        raise ValueError("--top-k and --table-size must be positive")
    pooled = pd.read_csv(args.pooled, sep="\t")
    by_method = pd.read_csv(args.by_method, sep="\t")
    validate_recurrence_inputs(pooled, by_method, args.top_k)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.pooled.with_name("recurrence_top10_named.tsv")
    if args.top_k != 10:
        table_path = table_path.with_name(f"recurrence_top{args.top_k}_named.tsv")
    write_named_top_k_table(pooled, table_path, args.top_k, args.table_size)
    pdf_path = args.output_dir / "drug_rank_metrics_vs_target_count_by_scope.pdf"
    png_path = args.output_dir / "drug_rank_metrics_vs_target_count_by_scope.png"
    plot_recurrence_metrics(recurrence_by_ranker(by_method), pdf_path, png_path, args.top_k)
    print(f"Wrote {pdf_path}, {png_path}, and {table_path}")


if __name__ == "__main__":
    main()
