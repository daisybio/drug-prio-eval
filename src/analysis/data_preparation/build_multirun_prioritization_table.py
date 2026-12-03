#!/usr/bin/env python3
"""Merge prioritization evaluation MultiQC TSV exports across result runs."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)

PRIORITIZATION_FILE = "multiqc_prioritizationevaluation.txt"
GENERAL_STATS_FILE = "multiqc_general_stats.txt"
INPUT_SEEDS_FILE = "multiqc_input_seeds.txt"

NAMESPACE_TOKENS = {"entrez", "ensembl", "uniprot", "symbol"}

TOPOLOGY_COLUMN_RENAMES = {
    "custom_content_topology-nodes": "topology_nodes",
    "custom_content_topology-edges": "topology_edges",
    "custom_content_topology-seeds": "topology_seeds",
    "custom_content_topology-diameter": "topology_diameter",
    "custom_content_topology-components": "topology_components",
    "custom_content_topology-largest_component": "topology_largest_component",
    "custom_content_topology-max_dist_to_seed": "topology_max_dist_to_seed",
    "custom_content_topology-isolated_nodes": "topology_isolated_nodes",
}

INPUT_SEED_COLUMN_RENAMES = {
    "Seeds": "seeds",
    "Not in network": "seeds_not_in_network",
}

VALIDATION_CONTEXT_COLUMNS = [
    "background_size",
    "positive_percentage",
    "true_drugs_original_count",
    "true_drugs_removed_count",
    "true_drugs_left_count",
    "true_drugs_file",
    "true_drug_ranks_json",
]

SYNTHETIC_FAILURE_REASON_COLUMN = "synthetic_failure_reason"


def setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge exported MultiQC prioritization evaluation TSVs across result runs.",
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--result-roots",
        nargs="+",
        type=Path,
        help="One or more result root directories to scan for multiqc_data folders.",
    )
    input_group.add_argument(
        "--results-parent",
        type=Path,
        help="Parent directory containing result roots to scan.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Merged output TSV path. If the filename ends with .gz, gzip compression is used.",
    )
    parser.add_argument(
        "--disorder-csv",
        required=True,
        type=Path,
        help="NeDRex disorder CSV with primaryDomainId and displayName columns.",
    )
    parser.add_argument(
        "--mondo-hierarchy-features-tsv",
        required=True,
        type=Path,
        help="TSV from build_mondo_hierarchy_features.py with disease_id-level MONDO hierarchy features.",
    )
    parser.add_argument(
        "--run-id-column",
        default="run_id",
        help="Name of the run ID column in the merged output.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level.",
    )
    return parser.parse_args()


def split_module_samples(df: pd.DataFrame) -> pd.DataFrame:
    disease_ids = []
    ppis = []
    namespaces = []
    module_algorithms = []

    for sample in df["Sample"]:
        tokens = sample.split(".")
        namespace_index = next(i for i, token in enumerate(tokens) if token.lower() in NAMESPACE_TOKENS)
        disease_ids.append(".".join(tokens[:2]))
        ppis.append(".".join(tokens[2:namespace_index]))
        namespaces.append(tokens[namespace_index])
        module_algorithms.append(tokens[namespace_index + 1])

    df = df.drop(columns=["Sample"]).copy()
    df.insert(0, "disease_id", disease_ids)
    df.insert(1, "ppi", ppis)
    df.insert(2, "namespace", namespaces)
    df.insert(3, "module_algorithm", module_algorithms)
    return df


def split_seed_samples(df: pd.DataFrame) -> pd.DataFrame:
    disease_ids = []
    ppis = []
    namespaces = []

    for sample in df["Sample"]:
        tokens = sample.split(".")
        namespace_index = next(i for i, token in enumerate(tokens) if token.lower() in NAMESPACE_TOKENS)
        disease_ids.append(".".join(tokens[:2]))
        ppis.append(".".join(tokens[2:namespace_index]))
        namespaces.append(tokens[namespace_index])

    df = df.drop(columns=["Sample"]).copy()
    df.insert(0, "disease_id", disease_ids)
    df.insert(1, "ppi", ppis)
    df.insert(2, "namespace", namespaces)
    return df


def resolve_result_roots(args: argparse.Namespace) -> list[Path]:
    if args.result_roots:
        roots = [path.resolve() for path in args.result_roots]
        for root in roots:
            prioritization_file = root / "multiqc" / "multiqc_data" / PRIORITIZATION_FILE
            if not prioritization_file.exists():
                raise FileNotFoundError(f"Expected prioritization evaluation file not found: {prioritization_file}")
    else:
        parent = args.results_parent.resolve()
        if not parent.exists():
            raise FileNotFoundError(f"Results parent does not exist: {parent}")
        if not parent.is_dir():
            raise NotADirectoryError(f"Results parent is not a directory: {parent}")
        roots = sorted(
            path.resolve()
            for path in parent.iterdir()
            if path.is_dir() and (path / "multiqc" / "multiqc_data" / PRIORITIZATION_FILE).exists()
        )
        if not roots:
            raise FileNotFoundError(
                f"No immediate child of {parent} contains multiqc/multiqc_data/{PRIORITIZATION_FILE}"
            )
    LOGGER.info("Resolved %d result root(s)", len(roots))
    return roots


def add_run_metadata(
    df: pd.DataFrame,
    result_root: Path,
    multiqc_data_dir: Path,
    run_id_column: str,
) -> pd.DataFrame:
    df = df.copy()
    df[run_id_column] = result_root.name
    df["result_root"] = str(result_root)
    df["multiqc_data_dir"] = str(multiqc_data_dir)
    df["multiqc_data_relative_path"] = str(multiqc_data_dir.relative_to(result_root))
    return df


def load_prioritization_table(
    multiqc_data_dir: Path,
    result_root: Path,
    run_id_column: str,
) -> pd.DataFrame:
    path = multiqc_data_dir / PRIORITIZATION_FILE
    LOGGER.info("Reading %s", path)
    df = pd.read_csv(path, sep="\t")

    parts = df["Sample"].str.rsplit(".", n=3, expand=True)
    parts.columns = ["prefix", "module_algorithm", "prioritization_source", "prioritization_algorithm"]

    prefix = parts["prefix"].str.split(".", n=2, expand=True)
    prefix.columns = ["disease_prefix", "disease_number", "ppi_namespace"]
    ppi_namespace = prefix["ppi_namespace"].str.rsplit(".", n=1, expand=True)
    ppi_namespace.columns = ["ppi", "namespace"]

    parsed_samples = pd.DataFrame({
        "disease_id": prefix["disease_prefix"] + "." + prefix["disease_number"],
        "sample_raw": df["Sample"],
        "ppi": ppi_namespace["ppi"],
        "namespace": ppi_namespace["namespace"],
        "module_algorithm": parts["module_algorithm"],
        "prioritization_source": parts["prioritization_source"],
        "prioritization_algorithm": parts["prioritization_algorithm"],
    })
    df = pd.concat([parsed_samples, df.drop(columns=["Sample"])], axis=1)

    warn_true_drug_file_mismatches(df, multiqc_data_dir)
    return add_run_metadata(df, result_root, multiqc_data_dir, run_id_column)


def warn_true_drug_file_mismatches(df: pd.DataFrame, multiqc_data_dir: Path) -> None:
    if "true_drugs_file" not in df.columns:
        LOGGER.warning("No true_drugs_file column found in %s", multiqc_data_dir / PRIORITIZATION_FILE)
        return

    comparable = df[["sample_raw", "disease_id", "true_drugs_file"]].dropna()
    if comparable.empty:
        return

    mismatches = []
    for row in comparable.itertuples(index=False):
        true_drugs_stem = Path(str(row.true_drugs_file)).stem
        if str(row.disease_id) != true_drugs_stem:
            mismatches.append((row.sample_raw, row.disease_id, row.true_drugs_file))

    if not mismatches:
        return

    preview = "; ".join(
        f"{sample_raw}: disease_id={disease_id}, true_drugs_file={true_drugs_file}"
        for sample_raw, disease_id, true_drugs_file in mismatches[:5]
    )
    LOGGER.warning(
        "Found %d rows where true_drugs_file does not match parsed disease_id in %s. Examples: %s",
        len(mismatches),
        multiqc_data_dir / PRIORITIZATION_FILE,
        preview,
    )


def load_general_stats_table(
    multiqc_data_dir: Path,
    result_root: Path,
    run_id_column: str,
) -> pd.DataFrame | None:
    path = multiqc_data_dir / GENERAL_STATS_FILE
    if not path.exists():
        LOGGER.warning("Optional metadata file missing: %s", path)
        return None

    LOGGER.info("Reading %s", path)
    df = pd.read_csv(path, sep="\t")
    df = df.rename(columns=TOPOLOGY_COLUMN_RENAMES)
    df = split_module_samples(df)
    df = add_run_metadata(df, result_root, multiqc_data_dir, run_id_column)

    keep_columns = [
        run_id_column,
        "multiqc_data_relative_path",
        "disease_id",
        "ppi",
        "namespace",
        "module_algorithm",
    ] + [col for col in df.columns if col.startswith("topology_")]
    return df[keep_columns]


def load_input_seeds_table(
    multiqc_data_dir: Path,
    result_root: Path,
    run_id_column: str,
) -> pd.DataFrame | None:
    path = multiqc_data_dir / INPUT_SEEDS_FILE
    if not path.exists():
        LOGGER.warning("Optional metadata file missing: %s", path)
        return None

    LOGGER.info("Reading %s", path)
    df = pd.read_csv(path, sep="\t")
    df = df.rename(columns=INPUT_SEED_COLUMN_RENAMES)
    df = split_seed_samples(df)
    df = add_run_metadata(df, result_root, multiqc_data_dir, run_id_column)

    keep_columns = [
        run_id_column,
        "multiqc_data_relative_path",
        "disease_id",
        "ppi",
        "namespace",
        "seeds",
        "seeds_not_in_network",
    ]
    return df[[col for col in keep_columns if col in df.columns]]


def true_drug_ranks_with_null_ranks(ranks_json: object) -> str:
    if pd.isna(ranks_json):
        return "[]"

    try:
        entries = json.loads(str(ranks_json))
    except json.JSONDecodeError:
        LOGGER.warning("Could not parse true_drug_ranks_json for synthetic failure row: %s", ranks_json)
        return "[]"

    if not isinstance(entries, list):
        return "[]"

    null_rank_entries = [
        {"drug_id": entry.get("drug_id"), "rank": None}
        for entry in entries
        if isinstance(entry, dict) and "drug_id" in entry
    ]
    return json.dumps(null_rank_entries, separators=(",", ":"))


def add_synthetic_failure_rows(
    prioritization_df: pd.DataFrame,
    general_stats: pd.DataFrame | None,
    run_id_column: str,
) -> pd.DataFrame:
    if SYNTHETIC_FAILURE_REASON_COLUMN not in prioritization_df.columns:
        prioritization_df[SYNTHETIC_FAILURE_REASON_COLUMN] = ""

    if general_stats is None or prioritization_df.empty:
        return prioritization_df

    key_columns = [
        run_id_column,
        "multiqc_data_relative_path",
        "disease_id",
        "ppi",
        "namespace",
        "module_algorithm",
        "prioritization_source",
        "prioritization_algorithm",
    ]
    sample_columns = key_columns[:5]
    methods = prioritization_df[["prioritization_source", "prioritization_algorithm"]].drop_duplicates()
    module_samples = general_stats[
        [
            run_id_column,
            "multiqc_data_relative_path",
            "disease_id",
            "ppi",
            "namespace",
            "module_algorithm",
            "topology_nodes",
        ]
    ].drop_duplicates()

    expected = module_samples.merge(methods, how="cross")
    actual = prioritization_df[key_columns].drop_duplicates()
    missing = expected.merge(actual, on=key_columns, how="left", indicator=True)
    missing = missing.loc[missing["_merge"] == "left_only"].drop(columns="_merge")
    LOGGER.info("Missing expected prioritization evaluation rows: %d", len(missing))
    if missing.empty:
        return prioritization_df

    sibling_context = (
        prioritization_df[sample_columns + VALIDATION_CONTEXT_COLUMNS]
        .drop_duplicates(subset=sample_columns)
    )
    missing = missing.merge(
        sibling_context,
        on=sample_columns,
        how="left",
        indicator="context_merge",
    )
    skipped_count = int((missing["context_merge"] == "left_only").sum())
    if skipped_count:
        LOGGER.info("Skipped %d missing rows with no sibling validation context", skipped_count)
    missing = missing.loc[missing["context_merge"] == "both"].drop(columns="context_merge")
    if missing.empty:
        return prioritization_df

    synthetic = pd.DataFrame(index=missing.index, columns=prioritization_df.columns)
    for column in key_columns:
        synthetic[column] = missing[column]
    synthetic["sample_raw"] = (
        missing["disease_id"].astype(str)
        + "."
        + missing["ppi"].astype(str)
        + "."
        + missing["namespace"].astype(str)
        + "."
        + missing["module_algorithm"].astype(str)
        + "."
        + missing["prioritization_source"].astype(str)
        + "."
        + missing["prioritization_algorithm"].astype(str)
    )
    for column in ["result_root", "multiqc_data_dir"]:
        if column in synthetic.columns:
            synthetic[column] = prioritization_df[column].iloc[0]
    for column in VALIDATION_CONTEXT_COLUMNS:
        synthetic[column] = missing[column]

    true_drugs_left = pd.to_numeric(synthetic["true_drugs_left_count"], errors="coerce")
    background_size = pd.to_numeric(synthetic["background_size"], errors="coerce")
    prevalence = (true_drugs_left / background_size).where(background_size > 0, 0.0)
    has_true_drugs = true_drugs_left > 0
    permutation_count = int(pd.to_numeric(prioritization_df["dcg_exceed_count"], errors="coerce").max())

    synthetic["empirical_DCG_based_p_value"] = 1.0
    synthetic["empirical_p_value_without_considering_ranks"] = 1.0
    synthetic["observed_DCG"] = 0.0
    synthetic["observed_NDCG"] = 0.0
    synthetic["observed_overlap"] = 0
    synthetic["observed_average_positive_rank"] = np.nan
    synthetic["observed_average_precision"] = np.where(has_true_drugs, prevalence, 0.0)
    synthetic["observed_AUPR"] = np.where(has_true_drugs, (1.0 + prevalence) / 2.0, 0.0)
    synthetic["observed_AUC"] = np.where(has_true_drugs, 0.5, np.nan)
    synthetic["dcg_exceed_count"] = permutation_count
    synthetic["overlap_exceed_count"] = permutation_count
    synthetic["candidate_count"] = 0
    synthetic["candidates_absent_from_background_count"] = 0
    synthetic["percent_true_drugs_found"] = 0.0
    synthetic["true_drug_ranks_json"] = synthetic["true_drug_ranks_json"].map(true_drug_ranks_with_null_ranks)
    synthetic[SYNTHETIC_FAILURE_REASON_COLUMN] = np.where(
        pd.to_numeric(missing["topology_nodes"], errors="coerce").fillna(0) == 0,
        "empty_module",
        "missing_evaluation",
    )

    reason_counts = synthetic[SYNTHETIC_FAILURE_REASON_COLUMN].value_counts().to_dict()
    LOGGER.info("Synthesized %d failure rows by reason: %s", len(synthetic), reason_counts)
    return pd.concat([prioritization_df, synthetic], ignore_index=True, sort=False)


def merge_optional_metadata(
    prioritization_df: pd.DataFrame,
    multiqc_data_dir: Path,
    result_root: Path,
    run_id_column: str,
) -> pd.DataFrame:
    merged = prioritization_df

    general_stats = load_general_stats_table(multiqc_data_dir, result_root, run_id_column)
    merged = add_synthetic_failure_rows(merged, general_stats, run_id_column)
    if general_stats is not None:
        merged = merged.merge(
            general_stats,
            on=[
                run_id_column,
                "multiqc_data_relative_path",
                "disease_id",
                "ppi",
                "namespace",
                "module_algorithm",
            ],
            how="left",
        )
        LOGGER.info("Merged general stats metadata: %d rows, %d columns", len(merged), len(merged.columns))

    input_seeds = load_input_seeds_table(multiqc_data_dir, result_root, run_id_column)
    if input_seeds is not None:
        merged = merged.merge(
            input_seeds,
            on=[
                run_id_column,
                "multiqc_data_relative_path",
                "disease_id",
                "ppi",
                "namespace",
            ],
            how="left",
        )
        LOGGER.info("Merged input seed metadata: %d rows, %d columns", len(merged), len(merged.columns))

    return merged


def load_result_root(result_root: Path, run_id_column: str) -> list[pd.DataFrame]:
    multiqc_data_dir = result_root / "multiqc" / "multiqc_data"
    params_files = sorted((result_root / "pipeline_info").glob("params_*.json"))
    if not params_files:
        raise FileNotFoundError(f"No params_*.json file found in {result_root / 'pipeline_info'}")

    with params_files[-1].open() as handle:
        params = json.load(handle)

    drug_approval_scope = "all_drugs" if params["includeNonApprovedDrugs"] else "approved_only"
    drug_target_scope = "direct_and_indirect_targets" if params["includeIndirectDrugs"] else "direct_targets_only"

    LOGGER.info("Processing %s", multiqc_data_dir)
    prioritization = load_prioritization_table(multiqc_data_dir, result_root, run_id_column)
    merged = merge_optional_metadata(prioritization, multiqc_data_dir, result_root, run_id_column)
    merged["drug_approval_scope"] = drug_approval_scope
    merged["drug_target_scope"] = drug_target_scope
    return [merged]


def order_columns(df: pd.DataFrame, run_id_column: str) -> pd.DataFrame:
    front_columns = [
        run_id_column,
        "disease_id",
        "disease_name",
        "mondo_min_depth",
        "mondo_max_depth",
        "mondo_num_parents",
        "mondo_num_ancestors",
        "mondo_num_children",
        "mondo_num_descendants",
        "is_cancer",
        "is_autoimmune_disease",
        "is_infectious_disease",
        "sample_raw",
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
    ]
    front_columns = [col for col in front_columns if col in df.columns]
    remaining_columns = [col for col in df.columns if col not in front_columns]
    return df[front_columns + remaining_columns]


def write_output(df: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    compression = "gzip" if output.name.endswith(".gz") else None
    LOGGER.info("Writing %d rows and %d columns to %s", len(df), len(df.columns), output)
    df.to_csv(output, sep="\t", index=False, compression=compression)


def add_prevalence_adjusted_ap_metrics(df: pd.DataFrame) -> None:
    background_size = pd.to_numeric(df["background_size"], errors="coerce")
    true_drugs_left = pd.to_numeric(df["true_drugs_left_count"], errors="coerce")
    observed_average_precision = pd.to_numeric(df["observed_average_precision"], errors="coerce")

    prevalence = (true_drugs_left / background_size).where(background_size > 0)
    df["true_drug_prevalence"] = prevalence

    log2_lift = pd.Series(np.nan, index=df.index, dtype=float)
    valid_log2_lift = (prevalence > 0) & (observed_average_precision > 0)
    log2_lift.loc[valid_log2_lift] = np.log2(
        observed_average_precision.loc[valid_log2_lift] / prevalence.loc[valid_log2_lift]
    )
    df["ap_log2_lift"] = log2_lift

    normalized_gain = pd.Series(np.nan, index=df.index, dtype=float)
    valid_gain = prevalence.notna() & observed_average_precision.notna() & (prevalence < 1)
    normalized_gain.loc[valid_gain] = (
        observed_average_precision.loc[valid_gain] - prevalence.loc[valid_gain]
    ) / (1 - prevalence.loc[valid_gain])
    df["ap_normalized_gain"] = normalized_gain


def build_multirun_table(args: argparse.Namespace) -> pd.DataFrame:
    roots = resolve_result_roots(args)
    if not roots:
        raise FileNotFoundError("No result roots with prioritization evaluation exports were found.")

    frames = []
    for result_root in roots:
        frames.extend(load_result_root(result_root, args.run_id_column))

    if not frames:
        raise FileNotFoundError("No prioritization evaluation exports were found.")

    combined = pd.concat(frames, ignore_index=True, sort=False)
    LOGGER.info("Combined %d result frame(s): %d rows, %d columns", len(frames), len(combined), len(combined.columns))
    LOGGER.info("Reading disorder names from %s", args.disorder_csv)
    disorders = pd.read_csv(args.disorder_csv, usecols=["primaryDomainId", "displayName"])
    disorders = disorders.rename(columns={"primaryDomainId": "disease_id", "displayName": "disease_name"})
    combined = combined.merge(disorders, on="disease_id", how="left")
    LOGGER.info("Merged disorder names: %d rows, %d columns", len(combined), len(combined.columns))
    LOGGER.info("Reading MONDO hierarchy features from %s", args.mondo_hierarchy_features_tsv)
    mondo_hierarchy_features = pd.read_csv(args.mondo_hierarchy_features_tsv, sep="\t")
    combined = combined.merge(mondo_hierarchy_features, on="disease_id", how="left")
    LOGGER.info("Merged MONDO hierarchy features: %d rows, %d columns", len(combined), len(combined.columns))
    LOGGER.info("Adding prevalence-adjusted AP metrics")
    add_prevalence_adjusted_ap_metrics(combined)
    return order_columns(combined, args.run_id_column)


def main() -> None:
    sys.argv = ["build_multirun_prioritization_table.py", "--output",
                "../../../results/multirun_prioritization/multirun_prioritization.tsv", "--result-roots",
                "../../../results/disorders_with_disgenet_seeds_and_target_drugs_direct_approved",
                "../../../results/disorders_with_disgenet_seeds_and_target_drugs_direct_nonapproved",
                "../../../results/disorders_with_disgenet_seeds_and_target_drugs_indirect_approved",
                "../../../results/disorders_with_disgenet_seeds_and_target_drugs_indirect_nonapproved",
                "--disorder-csv", "../../../data/nedrexDB_licensed/disorder.csv",
                "--mondo-hierarchy-features-tsv", "../../../data/input/mondo_hierarchy_features.tsv"]
    args = parse_args()
    setup_logging(args.log_level)
    combined = build_multirun_table(args)
    write_output(combined, args.output)


if __name__ == "__main__":
    main()
