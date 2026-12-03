#!/usr/bin/env python3
"""Write saved all-drug rankings to four compressed scope-partitioned TSVs."""

from __future__ import annotations

import argparse
import csv
import gzip
import logging
from contextlib import ExitStack
from pathlib import Path

from tqdm import tqdm

from drug_ranking_io import (
    INTERMEDIATE_COLUMNS,
    MASTER_COLUMNS,
    PARTITION_FILES,
    REPO_ROOT,
    RECURRENCE_DIR,
    find_applicable_ranking_files,
    load_applicable_ranking_manifest,
    load_ranked_drugs,
)


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument(
        "--master-evaluation-table",
        type=Path,
        default=REPO_ROOT / "results/multirun_prioritization/multirun_prioritization.tsv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RECURRENCE_DIR,
        help="Directory for the four scope-partitioned ranking files.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def write_ranking_partitions(
    ranking_path_by_key: dict[tuple[str, str], Path],
    manifest_by_key: dict[tuple[str, str], dict],
    output_dir: Path,
) -> tuple[int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    partition_paths = {
        key: output_dir / filename
        for key, filename in PARTITION_FILES.items()
    }
    ranking_count = 0
    drug_row_count = 0
    with ExitStack() as stack:
        writers = {}
        for key, path in partition_paths.items():
            handle = stack.enter_context(
                gzip.open(path, "wt", newline="", encoding="utf-8", compresslevel=6)
            )
            writers[key] = csv.DictWriter(
                handle,
                fieldnames=INTERMEDIATE_COLUMNS,
                delimiter="\t",
            )
        for writer in writers.values():
            writer.writeheader()

        for key, path in tqdm(
            sorted(ranking_path_by_key.items()),
            total=len(ranking_path_by_key),
            desc="Reading and writing rankings",
            unit="rankings",
        ):
            metadata = manifest_by_key[key]
            writer = writers[(metadata["target_scope"], metadata["approval_scope"])]
            for drug_id, score, rank_position in load_ranked_drugs(path):
                row = {column: metadata[column] for column in MASTER_COLUMNS}
                row.update(drug_id=drug_id, score=score, rank_position=rank_position)
                writer.writerow(row)
                drug_row_count += 1
            ranking_count += 1

    return ranking_count, drug_row_count


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=args.log_level, format="%(levelname)s: %(message)s")
    manifest = load_applicable_ranking_manifest(args.master_evaluation_table)
    manifest_by_key = {
        (row.run_id, row.sample_raw): row._asdict()
        for row in manifest[[*MASTER_COLUMNS, "target_scope", "approval_scope"]].itertuples(index=False)
    }
    ranking_paths = find_applicable_ranking_files(args.results_root)
    ranking_path_by_key = {
        (path.parents[3].name, path.stem): path
        for path in ranking_paths
    }
    if len(ranking_path_by_key) != len(ranking_paths):
        raise ValueError("Saved ranking files contain duplicate (run_id, sample_raw) keys")
    missing = set(manifest_by_key) - set(ranking_path_by_key)
    extra = set(ranking_path_by_key) - set(manifest_by_key)
    if missing or extra:
        raise ValueError(
            "Saved ranking files do not match applicable, non-synthetic master rows: "
            f"{len(missing)} missing, {len(extra)} extra"
        )

    LOGGER.info("Processing %d applicable ranking files", len(ranking_paths))
    ranking_count, drug_row_count = write_ranking_partitions(
        ranking_path_by_key,
        manifest_by_key,
        args.output_dir,
    )

    LOGGER.info(
        "Wrote four ranking partitions in %s: %d rankings, %d drug rows",
        args.output_dir,
        ranking_count,
        drug_row_count,
    )


if __name__ == "__main__":
    main()
