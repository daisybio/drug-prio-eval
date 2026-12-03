#!/usr/bin/env python3
"""Aggregate ranks and top-k recurrence from saved per-disease drug rankings."""

from __future__ import annotations

import argparse
import ast
import logging
from pathlib import Path

import pandas as pd
import polars as pl
from scipy.stats import spearmanr

from drug_ranking_io import (
    MASTER_COLUMNS,
    PARTITION_FILES,
    REPO_ROOT,
    RECURRENCE_DIR,
    load_applicable_ranking_manifest,
)


LOGGER = logging.getLogger(__name__)
METHOD_COLUMNS = [
    "module_algorithm",
    "prioritization_source",
    "prioritization_algorithm",
]
SCOPE_COLUMNS = ["target_scope", "approval_scope"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--master-evaluation-table",
        type=Path,
        default=REPO_ROOT / "results/multirun_prioritization/multirun_prioritization.tsv",
        help="Master table used as the ranking manifest and denominator source.",
    )
    parser.add_argument(
        "--partition-dir",
        type=Path,
        default=RECURRENCE_DIR,
        help="Directory containing the four scope-partitioned ranking TSVs.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT / "results",
        help="Results directory containing each run's PPI-specific drug background.",
    )
    parser.add_argument(
        "--input-disease-list",
        type=Path,
        default=REPO_ROOT / "data/input/disorder_sets/disorders_with_disgenet_seeds_and_target_drugs.csv",
        help="Disease IDs supplied to the source runs, one ID per line.",
    )
    parser.add_argument(
        "--drug-has-target",
        type=Path,
        default=REPO_ROOT / "data/nedrexDB_licensed/drug_has_target.csv",
    )
    parser.add_argument(
        "--drug-has-indication", type=Path,
        default=REPO_ROOT / "data/nedrexDB_licensed/drug_has_indication.csv",
    )
    parser.add_argument(
        "--drug-csv", type=Path, default=REPO_ROOT / "data/nedrexDB_licensed/drug.csv"
    )
    parser.add_argument(
        "--output-prefix", type=Path, default=RECURRENCE_DIR / "recurrence"
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def count_global_drug_targets(path: Path) -> pd.DataFrame:
    edges = pd.read_csv(path, usecols=["sourceDomainId", "targetDomainId"], dtype=str)
    edges = edges.dropna().drop_duplicates()
    edges["drug_id"] = edges["sourceDomainId"].str.removeprefix("drugbank.")
    return edges.groupby("drug_id", as_index=False).agg(global_target_count=("targetDomainId", "nunique"))


def count_true_drug_indications_by_scope(
    indications_path: Path,
    drugs_path: Path,
    target_drug_ids: set[str],
    diseases_by_scope: dict[tuple[str, str], set[str]],
) -> dict[tuple[str, str], dict[str, int]]:
    drugs = pd.read_csv(drugs_path, usecols=["primaryDomainId", "drugGroups"], dtype=str)
    drug_ids = drugs["primaryDomainId"].str.removeprefix("drugbank.")
    valid_drugs = target_drug_ids & set(drug_ids)
    approved_drugs = set()
    for drug_id, groups in zip(drug_ids, drugs["drugGroups"]):
        try:
            if "approved" in ast.literal_eval(groups):
                approved_drugs.add(drug_id)
        except (ValueError, SyntaxError, TypeError):
            continue
    indications = pd.read_csv(
        indications_path,
        usecols=["sourceDomainId", "targetDomainId"],
        dtype=str,
    )
    indications["drug_id"] = indications["sourceDomainId"].str.removeprefix("drugbank.")
    counts_by_scope = {}
    for scope_key, diseases in diseases_by_scope.items():
        eligible_drugs = valid_drugs
        if scope_key[1] == "approved_only":
            eligible_drugs = valid_drugs & approved_drugs
        selected = indications.loc[
            indications["targetDomainId"].isin(diseases)
            & indications["drug_id"].isin(eligible_drugs),
            ["drug_id", "targetDomainId"],
        ].drop_duplicates()
        counts_by_scope[scope_key] = (
            selected.groupby("drug_id")["targetDomainId"].nunique().astype(int).to_dict()
        )
    return counts_by_scope


def scan_ranking_partition(path: Path) -> pl.LazyFrame:
    text_columns = [*MASTER_COLUMNS, "drug_id"]
    return pl.scan_csv(
        path,
        separator="\t",
        schema_overrides={
            **{column: pl.Categorical for column in text_columns},
            "score": pl.Float64,
            "rank_position": pl.Float64,
        },
        low_memory=True,
    )


def rankings_available_expression(
    rankings_available: dict[tuple[str, str, str], int],
) -> pl.Expr:
    expression = pl.lit(None, dtype=pl.Int64)
    for method, available in rankings_available.items():
        condition = pl.all_horizontal(
            [pl.col(column) == value for column, value in zip(METHOD_COLUMNS, method)]
        )
        expression = pl.when(condition).then(pl.lit(available)).otherwise(expression)
    return expression.alias("rankings_available")


def aggregate_ranking_partition(
    path: Path,
    top_k: int,
    rankings_available: dict[tuple[str, str, str], int],
) -> pd.DataFrame:
    group_columns = [*METHOD_COLUMNS, "drug_id"]
    scan = scan_ranking_partition(path)
    available_expression = rankings_available_expression(rankings_available)
    summary = scan.group_by(group_columns).agg(
        pl.len().alias("rankings_present"),
        pl.col("rank_position").sum().alias("rank_sum"),
        pl.col("rank_position").mean().alias("mean_rank_when_present"),
        (pl.col("rank_position") <= top_k).sum().alias("top_k_count"),
    ).with_columns(available_expression)

    # Count identical ranks first, then locate the middle order statistics in
    # the observed ranks. Missing rankings occupy positions after all observed
    # ranks, so a middle position beyond rankings_present makes the median NA.
    rank_frequencies = (
        scan.group_by([*group_columns, "rank_position"])
        .agg(pl.len().alias("rank_frequency"))
        .sort([*group_columns, "rank_position"])
        .with_columns(
            pl.col("rank_frequency")
            .cum_sum()
            .over(group_columns)
            .alias("cumulative_frequency")
        )
        .with_columns(available_expression)
        .with_columns(
            (((pl.col("rankings_available") - 1) // 2) + 1).alias("median_lower_order"),
            ((pl.col("rankings_available") // 2) + 1).alias("median_upper_order"),
        )
    )
    middle_ranks = rank_frequencies.group_by(group_columns).agg(
        pl.col("rank_position")
        .filter(
            (pl.col("cumulative_frequency") - pl.col("rank_frequency")
             < pl.col("median_lower_order"))
            & (pl.col("cumulative_frequency") >= pl.col("median_lower_order"))
        )
        .first()
        .alias("median_lower_rank"),
        pl.col("rank_position")
        .filter(
            (pl.col("cumulative_frequency") - pl.col("rank_frequency")
             < pl.col("median_upper_order"))
            & (pl.col("cumulative_frequency") >= pl.col("median_upper_order"))
        )
        .first()
        .alias("median_upper_rank"),
    )
    summary = (
        summary.join(middle_ranks, on=group_columns, how="left")
        .with_columns(
            pl.when(
                pl.col("median_lower_rank").is_not_null()
                & pl.col("median_upper_rank").is_not_null()
            )
            .then((pl.col("median_lower_rank") + pl.col("median_upper_rank")) / 2)
            .otherwise(None)
            .alias("median_rank_including_missing")
        )
        .drop("median_lower_rank", "median_upper_rank")
        .collect(engine="streaming")
    )
    return pd.DataFrame(summary.to_dict(as_series=False))


def median_with_missing(values: pd.Series) -> float:
    """Median with missing values ordered after all observed numeric values."""
    observed = sorted(float(value) for value in values if pd.notna(value))
    lower_order = (len(values) - 1) // 2
    upper_order = len(values) // 2
    if upper_order >= len(observed):
        return float("nan")
    lower = observed[lower_order]
    upper = observed[upper_order]
    return (lower + upper) / 2


def load_scope_background_drug_ids(
    results_root: Path,
    manifest: pd.DataFrame,
) -> dict[tuple[str, str], set[str]]:
    scope_drug_ids = {}
    for (scope, approval), scope_manifest in manifest.groupby(
        ["target_scope", "approval_scope"], observed=True
    ):
        drug_ids = set()
        runs = scope_manifest[["run_id", "ppi", "namespace"]].drop_duplicates()
        for run_id, ppi, namespace in runs.itertuples(index=False, name=None):
            background_path = (
                results_root
                / run_id
                / "drug_prioritization/offline_inputs"
                / f"{ppi}.{namespace}.drug_background.tsv"
            )
            if not background_path.exists():
                raise FileNotFoundError(f"Drug background not found: {background_path}")
            background = pd.read_csv(
                background_path, sep="\t", usecols=["drug_id"], dtype=str
            )
            drug_ids.update(background["drug_id"].dropna())
        scope_drug_ids[(scope, approval)] = drug_ids
        LOGGER.info("%s/%s: %d drugs in PPI-specific backgrounds", scope, approval, len(drug_ids))
    return scope_drug_ids


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s: %(message)s")
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    partition_paths = {
        key: args.partition_dir / PARTITION_FILES[key]
        for key in PARTITION_FILES
    }
    missing_files = [path for path in partition_paths.values() if not path.exists()]
    if missing_files:
        raise FileNotFoundError(
            "Ranking partitions are missing: " + ", ".join(map(str, missing_files))
            + ". Run build_all_drug_rankings.py first."
        )

    manifest = load_applicable_ranking_manifest(args.master_evaluation_table)
    LOGGER.info(
        "Loaded %d applicable non-synthetic rankings from the master table",
        len(manifest),
    )
    input_disease_count = sum(bool(line.strip()) for line in args.input_disease_list.read_text().splitlines())
    scope_diseases = {
        key: set(group["disease_id"])
        for key, group in manifest.groupby(["target_scope", "approval_scope"], observed=True)
    }
    rankings_available = (
        manifest.groupby(["target_scope", "approval_scope", *METHOD_COLUMNS], observed=True)
        .size()
        .to_dict()
    )
    scope_denominators = (
        manifest.groupby(["target_scope", "approval_scope"], observed=True)
        .size()
        .to_dict()
    )

    scope_universes = load_scope_background_drug_ids(args.results_root, manifest)

    method_frames = []
    for (scope, approval), path in partition_paths.items():
        LOGGER.info(
            "%s: aggregating %d applicable rankings from the master table",
            path.name,
            scope_denominators[(scope, approval)],
        )

        LOGGER.info("Aggregating %s with Polars streaming", path.name)
        method_availability = {
            (module, source, algorithm): available
            for (scope_key, approval_key, module, source, algorithm), available
            in rankings_available.items()
            if scope_key == scope and approval_key == approval
        }
        frame = aggregate_ranking_partition(path, args.top_k, method_availability)
        frame["target_scope"] = scope
        frame["approval_scope"] = approval
        method_frames.append(frame)

    if not method_frames:
        raise ValueError("Ranking partitions contain no drug rows")
    by_method = pd.concat(method_frames, ignore_index=True)
    del method_frames

    drug_targets = count_global_drug_targets(args.drug_has_target)
    global_target_counts = drug_targets.set_index("drug_id")["global_target_count"]
    target_drug_ids = set(drug_targets["drug_id"])
    true_disease_counts_by_scope = count_true_drug_indications_by_scope(
        args.drug_has_indication,
        args.drug_csv,
        target_drug_ids,
        scope_diseases,
    )
    by_method["inclusion_rate"] = by_method["rankings_present"] / by_method["rankings_available"]
    by_method["top_k_rate_all_rankings"] = by_method["top_k_count"] / by_method["rankings_available"]
    by_method["top_k_rate_when_present"] = by_method["top_k_count"] / by_method["rankings_present"]
    drug_names = pd.read_csv(
        args.drug_csv,
        usecols=["primaryDomainId", "displayName"],
        dtype=str,
    )
    drug_names["drug_id"] = drug_names["primaryDomainId"].str.removeprefix("drugbank.")
    drug_name_lookup = drug_names.set_index("drug_id")["displayName"]
    by_method["drug_name"] = by_method["drug_id"].map(drug_name_lookup)
    by_method = by_method.merge(drug_targets, on="drug_id", how="left")
    by_method["global_target_count"] = by_method["global_target_count"].fillna(0).astype(int)
    by_method["true_disease_count"] = [
        true_disease_counts_by_scope[(row.target_scope, row.approval_scope)].get(row.drug_id, 0)
        for row in by_method.itertuples(index=False)
    ]
    by_method["top_k"] = args.top_k

    # Include background drugs that never appear in any saved ranking rows.
    completed = []
    for (scope, approval, module, source, algorithm), available in rankings_available.items():
        present = by_method.loc[
            (by_method["target_scope"] == scope) & (by_method["approval_scope"] == approval)
            & (by_method["module_algorithm"] == module) & (by_method["prioritization_source"] == source)
            & (by_method["prioritization_algorithm"] == algorithm)
        ].set_index("drug_id")
        universe = scope_universes[(scope, approval)]
        missing_ids = universe - set(present.index)
        if missing_ids:
            missing_ids = sorted(missing_ids)
            completed.append(pd.DataFrame({
                "drug_id": missing_ids,
                "rankings_available": available,
                "rankings_present": 0,
                "rank_sum": 0,
                "mean_rank_when_present": float("nan"),
                "top_k_count": 0,
                "target_scope": scope,
                "approval_scope": approval,
                "module_algorithm": module,
                "prioritization_source": source,
                "prioritization_algorithm": algorithm,
                "inclusion_rate": 0.0,
                "top_k_rate_all_rankings": 0.0,
                "top_k_rate_when_present": float("nan"),
                "median_rank_including_missing": float("nan"),
                "drug_name": [drug_name_lookup.get(drug_id, "") for drug_id in missing_ids],
                "global_target_count": [
                    int(value) if pd.notna(value) else 0
                    for value in global_target_counts.reindex(missing_ids)
                ],
                "true_disease_count": [
                    true_disease_counts_by_scope[(scope, approval)].get(drug_id, 0)
                    for drug_id in missing_ids
                ],
                "top_k": args.top_k,
            }))
    if completed:
        by_method = pd.concat([by_method, *completed], ignore_index=True)

    pooled = by_method.groupby([*SCOPE_COLUMNS, "drug_id"], observed=True).agg(
        rankings_present=("rankings_present", "sum"),
        rank_sum=("rank_sum", "sum"),
        top_k_count=("top_k_count", "sum"),
        median_of_method_medians_including_missing=(
            "median_rank_including_missing", median_with_missing
        ),
        median_method_presence_rate=("inclusion_rate", "median"),
        global_target_count=("global_target_count", "first"),
        true_disease_count=("true_disease_count", "first"),
        drug_name=("drug_name", "first"),
    ).reset_index()
    pooled["rankings_available"] = [
        scope_denominators[(row.target_scope, row.approval_scope)]
        for row in pooled.itertuples(index=False)
    ]
    pooled["mean_rank_when_present"] = pooled["rank_sum"] / pooled["rankings_present"]
    pooled["inclusion_rate"] = pooled["rankings_present"] / pooled["rankings_available"]
    pooled["top_k_rate_all_rankings"] = pooled["top_k_count"] / pooled["rankings_available"]
    pooled["top_k_rate_when_present"] = pooled["top_k_count"] / pooled["rankings_present"]
    pooled["top_k"] = args.top_k

    overview_rows = []
    for (scope, approval), group in pooled.groupby(SCOPE_COLUMNS, observed=True):
        corr_presence = spearmanr(group["global_target_count"], group["inclusion_rate"], nan_policy="omit")
        corr_topk = spearmanr(group["global_target_count"], group["top_k_rate_all_rankings"], nan_policy="omit")
        overview_rows.append({
            "target_scope": scope,
            "approval_scope": approval,
            "input_disease_ids": input_disease_count,
            "diseases_with_rankings": len(scope_diseases[(scope, approval)]),
            "drug_count": group["drug_id"].nunique(),
            "rankings_available": int(group["rankings_available"].max()),
            "median_global_target_count": group["global_target_count"].median(),
            "median_inclusion_rate": group["inclusion_rate"].median(),
            "median_top_k_rate_all_rankings": group["top_k_rate_all_rankings"].median(),
            "spearman_targets_vs_inclusion_rate": corr_presence.statistic,
            "spearman_targets_vs_top_k_rate": corr_topk.statistic,
            "top_k": args.top_k,
        })
    overview = pd.DataFrame(overview_rows)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    by_method_path = args.output_prefix.with_name(args.output_prefix.name + "_by_method.tsv")
    pooled_path = args.output_prefix.with_name(args.output_prefix.name + "_pooled.tsv")
    overview_path = args.output_prefix.with_name(args.output_prefix.name + "_overview.tsv")
    by_method.sort_values(
        [*SCOPE_COLUMNS, *METHOD_COLUMNS, "top_k_count", "rankings_present", "median_rank_including_missing"],
        ascending=[True] * 5 + [False, False, True], na_position="last",
    ).to_csv(by_method_path, sep="\t", index=False)
    pooled.sort_values(
        [*SCOPE_COLUMNS, "top_k_count", "rankings_present", "median_of_method_medians_including_missing"],
        ascending=[True, True, False, False, True], na_position="last",
    ).to_csv(pooled_path, sep="\t", index=False)
    overview.to_csv(overview_path, sep="\t", index=False)
    LOGGER.info("Wrote %s, %s, and %s", by_method_path, pooled_path, overview_path)


if __name__ == "__main__":
    main()
