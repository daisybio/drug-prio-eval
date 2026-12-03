"""Read and rank saved drug-prioritization CSVs for the multirun analysis."""

from __future__ import annotations

import csv
import itertools
from pathlib import Path

import pandas as pd
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parent.joinpath("..", "..", "..", "..").resolve()
RECURRENCE_DIR = REPO_ROOT / "results/multirun_prioritization/drug_rank_recurrence"
SOURCES = {"offline_gt", "offline_netmedpy"}
VALID_RANKERS = {
    "direct": {"degree", "harmonic_centrality", "trustrank"},
    "indirect": {"harmonic_centrality", "network_proximity", "trustrank"},
}
MASTER_COLUMNS = [
    "run_id",
    "disease_id",
    "sample_raw",
    "ppi",
    "namespace",
    "module_algorithm",
    "prioritization_source",
    "prioritization_algorithm",
    "drug_approval_scope",
    "drug_target_scope",
]
INTERMEDIATE_COLUMNS = [*MASTER_COLUMNS, "drug_id", "score", "rank_position"]
TARGET_SCOPE_MAP = {
    "direct_targets_only": "direct",
    "direct_and_indirect_targets": "indirect",
}
PARTITION_FILES = {
    ("direct", "approved_only"): "rankings_direct_targets_approved_only.tsv.gz",
    ("direct", "all_drugs"): "rankings_direct_targets_all_drugs.tsv.gz",
    ("indirect", "approved_only"): "rankings_direct_and_indirect_targets_approved_only.tsv.gz",
    ("indirect", "all_drugs"): "rankings_direct_and_indirect_targets_all_drugs.tsv.gz",
}


def find_applicable_ranking_files(results_root: Path) -> list[Path]:
    ranking_paths = []
    candidates = results_root.glob("disorders*/drug_prioritization/offline/*/*.csv")
    for path in tqdm(candidates, desc="Finding ranking files", unit="files"):
        if path.name.endswith(".drug_predictions.csv"):
            continue
        run_name = path.parents[3].name
        if "_direct_" in run_name:
            scope = "direct"
        elif "_indirect_" in run_name:
            scope = "indirect"
        else:
            continue
        parts = path.stem.split(".")
        source_index = next((i for i, part in enumerate(parts) if part in SOURCES), None)
        if source_index is None:
            continue
        algorithm = ".".join(parts[source_index + 1 :])
        if algorithm in VALID_RANKERS[scope]:
            ranking_paths.append(path)
    return ranking_paths


def load_applicable_ranking_manifest(path: Path):
    manifest = pd.read_csv(
        path,
        sep="\t",
        usecols=[*MASTER_COLUMNS, "synthetic_failure_reason"],
        dtype={"run_id": str, "sample_raw": str},
        low_memory=False,
    )
    manifest["target_scope"] = manifest["drug_target_scope"].map(TARGET_SCOPE_MAP)
    valid_ranker = (
        manifest["target_scope"].eq("direct")
        & manifest["prioritization_algorithm"].isin(VALID_RANKERS["direct"])
    ) | (
        manifest["target_scope"].eq("indirect")
        & manifest["prioritization_algorithm"].isin(VALID_RANKERS["indirect"])
    )
    applicable = manifest.loc[
        manifest["synthetic_failure_reason"].isna()
        & manifest["prioritization_source"].isin(SOURCES)
        & valid_ranker
    ].copy()
    applicable["approval_scope"] = applicable["drug_approval_scope"]
    if applicable.duplicated(["run_id", "sample_raw"]).any():
        raise ValueError("Applicable master rows contain duplicate (run_id, sample_raw) keys")
    return applicable


def load_ranked_drugs(path: Path) -> list[tuple[str, float, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        missing = {"drugId", "score"} - set(header)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        drug_id_index = header.index("drugId")
        score_index = header.index("score")
        result_index = header.index("isResult") if "isResult" in header else None
        rows = []
        for row in reader:
            if len(row) <= max(drug_id_index, score_index):
                continue
            drug_id = row[drug_id_index].strip()
            score = row[score_index]
            if not drug_id or not score:
                continue
            if result_index is not None and (
                len(row) <= result_index or row[result_index].strip().lower() != "true"
            ):
                continue
            rows.append((drug_id, float(score)))

    rows.sort(key=lambda row: row[1], reverse=True)
    ranked = []
    seen = set()
    position = 1
    for _, score_group_iter in itertools.groupby(rows, key=lambda row: row[1]):
        score_group = list(score_group_iter)
        tie_rank = position + (len(score_group) - 1) / 2
        for drug_id, score in score_group:
            if drug_id not in seen:
                ranked.append((drug_id, score, tie_rank))
                seen.add(drug_id)
        position += len(score_group)
    return ranked
