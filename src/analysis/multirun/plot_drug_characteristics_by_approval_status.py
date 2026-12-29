#!/usr/bin/env python3
"""Plot approval status, direct-target coverage and STRING target counts."""

from __future__ import annotations

import argparse
import gzip
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.ticker import StrMethodFormatter

from drug_rank_recurrence.drug_ranking_io import (
    PARTITION_FILES,
    RECURRENCE_DIR,
    REPO_ROOT,
    load_applicable_ranking_manifest,
)


MASTER_TABLE = REPO_ROOT / "results/multirun_prioritization/multirun_prioritization.tsv"
BACKGROUND = (
    REPO_ROOT / "results/disorders_with_disgenet_seeds_and_target_drugs_indirect_nonapproved"
    / "drug_prioritization/offline_inputs/string.human_links_v12_0_min700.Entrez.drug_background.tsv"
)
OUTPUT = (
    REPO_ROOT / "plots/multirun_prioritization/drug_approval_scope"
    / "drug_approval_and_target_coverage.pdf"
)
COLORS = ["#0072B2", "#D55E00"]
GROUP_LABELS = ["Approved", "Non-approved"]


def load_background(path: Path) -> pl.DataFrame:
    background = pl.read_csv(
        path, separator="\t",
        schema_overrides={"drug_id": pl.String, "approved": pl.Boolean, "n_targets": pl.Int64},
    ).select("drug_id", "approved", "n_targets", "targets")
    if (
        background["drug_id"].null_count()
        or background["drug_id"].n_unique() != background.height
        or background["approved"].null_count()
        or background["n_targets"].null_count()
        or background["targets"].null_count()
    ):
        raise ValueError("Background must have unique drug IDs and complete approval and target data")
    target_counts = background["targets"].str.split(";").list.n_unique()
    if (background["n_targets"] != target_counts).any() or (background["n_targets"] < 1).any():
        raise ValueError("Background target counts must match distinct retained targets")
    if background["approved"].n_unique() != 2:
        raise ValueError("Background must contain both approval groups")
    return background


def ranking_batches(path: Path, columns: list[str]):
    """Read bounded gzip chunks because a compressed CSV can expand substantially."""
    with gzip.open(path, "rb") as handle:
        header = handle.readline()
        if b"module_algorithm" in header.strip().split(b"\t"):
            columns = [*columns, "module_algorithm"]
        schema = {column: pl.Float64 if column == "rank_position" else pl.String for column in columns}
        while chunk := handle.read(32 * 1024 * 1024):
            chunk += handle.readline()  # Finish the last TSV record.
            batch = pl.read_csv(
                io.BytesIO(header + chunk), separator="\t", columns=columns,
                schema_overrides=schema, low_memory=True,
            )
            if "module_algorithm" in columns:
                batch = batch.filter(pl.col("module_algorithm") != "robust_bias_aware")
            yield batch


def add_counts(total: pl.DataFrame | None, batch: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    if total is None:
        return batch
    return pl.concat([total, batch]).group_by(keys).agg(pl.col("count").sum())


def add_approval(batch: pl.DataFrame, background: pl.DataFrame) -> pl.DataFrame:
    joined = batch.join(background.select("drug_id", "approved"), on="drug_id", how="left")
    if joined["approved"].null_count():
        raise ValueError("Ranking contains drug IDs absent from the STRING background")
    return joined


def rank_frequencies(path: Path, background: pl.DataFrame) -> pl.DataFrame:
    total = None
    keys = ["approved", "rank_position"]
    for batch in ranking_batches(path, ["drug_id", "rank_position"]):
        batch = add_approval(batch, background)
        ranks = batch["rank_position"]
        if ranks.null_count() or not ranks.is_finite().all() or (ranks < 1).any():
            raise ValueError("Rank positions must be finite and at least 1")
        counts = batch.lazy().group_by(keys).agg(pl.len().cast(pl.UInt64).alias("count"))
        total = add_counts(total, counts.collect(engine="streaming"), keys)
    if total is None:
        raise ValueError(f"No ranked drugs in {path}")
    return total.sort(keys)


def direct_candidate_counts(path: Path, background: pl.DataFrame) -> pl.DataFrame:
    total = None
    keys = ["run_id", "sample_raw", "approved"]
    for batch in ranking_batches(path, ["run_id", "sample_raw", "drug_id"]):
        batch = add_approval(batch, background)
        counts = batch.lazy().group_by(keys).agg(pl.len().cast(pl.UInt64).alias("count"))
        total = add_counts(total, counts.collect(engine="streaming"), keys)
    if total is None:
        raise ValueError(f"No ranking rows in {path}")
    return total


def load_manifest(path: Path) -> pd.DataFrame:
    manifest = load_applicable_ranking_manifest(path)
    manifest = manifest.loc[manifest["module_algorithm"] != "robust_bias_aware"]
    counts = pd.read_csv(
        path, sep="\t", usecols=["run_id", "sample_raw", "candidate_count"],
        dtype={"run_id": str, "sample_raw": str},
    )
    return manifest.merge(counts, on=["run_id", "sample_raw"], validate="one_to_one")


def coverage_by_configuration(manifest: pd.DataFrame, counts: pl.DataFrame, background: pl.DataFrame) -> pd.DataFrame:
    direct = manifest.loc[
        (manifest["target_scope"] == "direct") & (manifest["approval_scope"] == "all_drugs")
    ].copy()
    if direct.empty:
        raise ValueError("No direct/all-drug configurations in the manifest")

    counts = counts.group_by(["run_id", "sample_raw"]).agg(
        pl.col("count").sum().alias("observed_count"),
        pl.when(pl.col("approved")).then(pl.col("count")).otherwise(0).sum().alias("approved_count"),
    )
    counts = pd.DataFrame(counts.to_dicts(), columns=["run_id", "sample_raw", "observed_count", "approved_count"])
    counts = counts.astype({"observed_count": "int64", "approved_count": "int64"})
    direct = direct.merge(counts, on=["run_id", "sample_raw"], how="left", validate="one_to_one")
    count_columns = ["observed_count", "approved_count"]
    direct[count_columns] = direct[count_columns].fillna(0).astype("int64")
    if (direct["observed_count"] != direct["candidate_count"]).any():
        raise ValueError("Direct ranking counts disagree with the manifest")
    direct["non_approved_count"] = direct["observed_count"] - direct["approved_count"]
    approved_total = background["approved"].sum()
    direct["approved_coverage"] = 100 * direct["approved_count"] / approved_total
    direct["non_approved_coverage"] = (
        100 * direct["non_approved_count"] / (background.height - approved_total)
    )
    coverage = direct[["approved_coverage", "non_approved_coverage"]]
    if ((coverage < 0) | (coverage > 100)).any().any():
        raise ValueError("Coverage outside 0–100%")
    return direct


def rank_box_stats(frequencies: pl.DataFrame) -> dict:
    """Calculate ordinary boxplot statistics from counts of distinct ranks."""
    ranks = frequencies["rank_position"].to_numpy()
    counts = frequencies["count"].to_numpy()
    cumulative = np.cumsum(counts)
    size = int(cumulative[-1])

    def quantile(p: float) -> float:
        position = (size - 1) * p
        lower = int(np.floor(position))
        upper = int(np.ceil(position))
        a = ranks[np.searchsorted(cumulative, lower, side="right")]
        b = ranks[np.searchsorted(cumulative, upper, side="right")]
        return float(a + (b - a) * (position - lower))

    q1, median, q3 = (quantile(p) for p in (0.25, 0.5, 0.75))
    within = ranks[(ranks >= q1 - 1.5 * (q3 - q1)) & (ranks <= q3 + 1.5 * (q3 - q1))]
    return {"q1": q1, "med": median, "q3": q3, "whislo": within.min(), "whishi": within.max(), "fliers": []}


def draw_approval_panels(axes, frequencies: pl.DataFrame, coverage: pd.DataFrame, background: pl.DataFrame) -> None:
    stats = [rank_box_stats(frequencies.filter(pl.col("approved") == group)) for group in (True, False)]
    median_style = {"color": "#222222", "linewidth": 1.4}
    boxes = axes[0].bxp(stats, widths=0.5, showfliers=False, patch_artist=True, medianprops=median_style)
    for box, color in zip(boxes["boxes"], COLORS):
        box.set_facecolor(color)
        box.set_alpha(0.75)
    axes[0].set_xticks([1, 2], GROUP_LABELS)
    axes[0].set_ylabel("Rank (direct + indirect)")
    max_rank = frequencies["rank_position"].max()
    axes[0].set_ylim(max_rank * 1.03, -max_rank * 0.02)
    if max_rank >= 2_000:
        axes[0].set_yticks([1, *np.arange(1_000, max_rank + 1, 1_000)])
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    for ax, values in (
        (axes[1], [coverage["approved_coverage"], coverage["non_approved_coverage"]]),
        (axes[2], [background.filter(pl.col("approved") == group)["n_targets"].to_numpy() for group in (True, False)]),
    ):
        boxes = ax.boxplot(values, widths=0.5, showfliers=False, patch_artist=True, medianprops=median_style)
        for box, color in zip(boxes["boxes"], COLORS):
            box.set_facecolor(color)
            box.set_alpha(0.75)
        ax.set_xticks([1, 2], GROUP_LABELS)
    axes[1].set_ylabel("Direct coverage (%)")
    axes[1].set_ylim(bottom=0)
    axes[2].set_ylabel("STRING targets per drug")
    axes[2].set_yscale("log")
    axes[2].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8)


def plot_figure(frequencies: pl.DataFrame, coverage: pd.DataFrame, background: pl.DataFrame, output: Path) -> None:
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(8.1, 2.9), layout="constrained")
    draw_approval_panels(axes, frequencies, coverage, background)
    for ax, label in zip(axes, "ABC"):
        ax.set_title(label, loc="left", fontsize=10, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def load_approval_data(partition_dir: Path, master_table: Path, drug_background: Path):
    background = load_background(drug_background)
    manifest = load_manifest(master_table)
    print("Reading indirect/all ranks...", flush=True)
    frequencies = rank_frequencies(partition_dir / PARTITION_FILES[("indirect", "all_drugs")], background)
    print("Reading direct/all candidates...", flush=True)
    counts = direct_candidate_counts(partition_dir / PARTITION_FILES[("direct", "all_drugs")], background)
    coverage = coverage_by_configuration(manifest, counts, background)
    return frequencies, coverage, background


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition-dir", type=Path, default=RECURRENCE_DIR)
    parser.add_argument("--master-evaluation-table", type=Path, default=MASTER_TABLE)
    parser.add_argument("--drug-background", type=Path, default=BACKGROUND)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summary-dir", type=Path, help="Optionally write the plotted summaries as TSV files.")
    args = parser.parse_args()
    frequencies, coverage, background = load_approval_data(
        args.partition_dir, args.master_evaluation_table, args.drug_background
    )
    if args.summary_dir:
        args.summary_dir.mkdir(parents=True, exist_ok=True)
        frequencies.write_csv(args.summary_dir / "rank_frequencies.tsv", separator="\t")
        coverage.to_csv(args.summary_dir / "direct_coverage.tsv", sep="\t", index=False)
    plot_figure(frequencies, coverage, background, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
