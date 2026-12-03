#!/usr/bin/env python3

"""
Propagate disease associations upward through the disorder hierarchy.

This script is designed to work for edge tables where the disease is stored in
one column and the associated source entity is stored in another column, for
example:

- drug_has_indication: sourceDomainId -> targetDomainId
- gene_associated_with_disorder: sourceDomainId -> targetDomainId

The main output is a deduplicated propagated association table that preserves
the original source/disease column names and adds propagation metadata. A
second detail table records which child disease(s) supported each propagated
ancestor association.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import deque
from pathlib import Path

import pandas as pd

from drug_indication_hierarchy import load_disorder_subtype_df, make_ancestor_getter

logger = logging.getLogger(__name__)


def parse_args():
    """Define and parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Propagate disease associations upward through the disorder hierarchy "
            "for generic source->disease annotation tables."
        )
    )
    parser.add_argument(
        "--associations",
        required=True,
        type=Path,
        help="Input association TSV/CSV file.",
    )
    parser.add_argument(
        "--subtype-file",
        default="../../data/nedrexdb_licensed/disorder_is_subtype_of_disorder.csv",
        type=Path,
        help="Disorder subtype CSV with sourceDomainId and targetDomainId.",
    )
    parser.add_argument(
        "--source-column",
        default="sourceDomainId",
        help="Column containing the associated source entity.",
    )
    parser.add_argument(
        "--disease-column",
        default="targetDomainId",
        help="Column containing the disease/disorder identifier.",
    )
    parser.add_argument(
        "--sep",
        default=",",
        help="Field separator for the input association file. Default: ','.",
    )
    parser.add_argument(
        "-p",
        "--prefix",
        required=True,
        type=str,
        help="Prefix for output files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output propagated association TSV path. Defaults to <prefix>.propagated.tsv.",
    )
    parser.add_argument(
        "--details-output",
        type=Path,
        help=(
            "Output propagation details TSV path. "
            "Defaults to <prefix>.propagation_details.tsv."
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


def load_associations(
    associations_path: Path,
    source_column: str,
    disease_column: str,
    sep: str,
) -> pd.DataFrame:
    """Load the generic source->disease association file."""
    logger.info("Loading associations from %s", associations_path)
    associations_df = pd.read_csv(associations_path, sep=sep, dtype=str).fillna("")

    required_columns = {source_column, disease_column}
    missing_columns = sorted(required_columns - set(associations_df.columns))
    if missing_columns:
        raise ValueError(
            f"Missing required association columns: {missing_columns}. "
            f"Available columns: {list(associations_df.columns)}"
        )

    associations_df = associations_df[
        (associations_df[source_column].astype(str) != "")
        & (associations_df[disease_column].astype(str) != "")
    ].copy()

    logger.info("Loaded %d non-empty association rows", len(associations_df))
    return associations_df


def build_parent_map(disorder_subtype_df: pd.DataFrame) -> dict[str, set[str]]:
    """Build child -> immediate parents mapping."""
    return (
        disorder_subtype_df.groupby("sourceDomainId")["targetDomainId"]
        .apply(lambda values: set(map(str, values)))
        .to_dict()
    )


def get_ancestor_distances(
    disease_id: str,
    parent_map: dict[str, set[str]],
) -> dict[str, int]:
    """
    Return the shortest upward distance from a disease to each ancestor.

    Distances are counted in immediate subtype edges.
    """
    visited_distances: dict[str, int] = {}
    queue = deque([(disease_id, 0)])

    while queue:
        current_disease, current_distance = queue.popleft()
        for parent_id in parent_map.get(current_disease, set()):
            next_distance = current_distance + 1
            if parent_id in visited_distances and visited_distances[parent_id] <= next_distance:
                continue
            visited_distances[parent_id] = next_distance
            queue.append((parent_id, next_distance))

    return visited_distances


def propagate_disease_associations(
    associations_df: pd.DataFrame,
    parent_map: dict[str, set[str]],
    get_ancestors,
    source_column: str,
    disease_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Propagate source->disease associations to all ancestor diseases.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - deduplicated propagated association table
        - detailed propagation evidence table

    Propagated association columns
    ------------------------------
    source_column
        The source entity ID, for example a drug ID or gene ID.
    disease_column
        The disease/disorder ID for the original or propagated association.
    is_original
        True if the exact source->disease pair already existed in the input file.
    is_propagated
        True if the pair is supported by upward propagation from at least one
        descendant disease. Original-only rows remain False here.
    n_supporting_child_diseases
        Number of distinct child/input diseases that support this propagated
        ancestor association.
    supporting_child_diseases
        JSON-encoded list of child disease IDs from which this association was
        propagated upward.
    min_propagation_distance
        Shortest number of subtype edges between any supporting child disease
        and the propagated ancestor disease. Empty for rows that are only
        original and never added via propagation.

    Propagation details columns
    ---------------------------
    source_column
        The source entity ID, for example a drug ID or gene ID.
    disease_column
        The propagated ancestor disease receiving the association.
    propagated_from_disease_id
        The child/original disease from which the association was propagated.
    propagation_distance
        Number of subtype edges between `propagated_from_disease_id` and the
        propagated ancestor disease.
    already_present_as_original
        True if the propagated source->ancestor pair was already present in the
        original input association table before propagation.
    """
    pair_records: dict[tuple[str, str], dict] = {}
    propagation_detail_rows: list[dict] = []

    base_pairs_df = (
        associations_df[[source_column, disease_column]]
        .astype(str)
        .drop_duplicates()
        .rename(columns={source_column: "source_id", disease_column: "disease_id"})
    )
    original_pair_set = set(base_pairs_df.itertuples(index=False, name=None))

    for source_id, disease_id in sorted(original_pair_set):
        pair_records[(source_id, disease_id)] = {
            source_column: source_id,
            disease_column: disease_id,
            "is_original": True,
            "is_propagated": False,
            "n_supporting_child_diseases": 0,
            "supporting_child_diseases": [],
            "min_propagation_distance": "",
        }

    for source_id, disease_id in sorted(original_pair_set):
        ancestor_ids = get_ancestors(disease_id)
        ancestor_distances = get_ancestor_distances(disease_id, parent_map)

        for ancestor_id in sorted(
            ancestor_ids,
            key=lambda ancestor: (ancestor_distances[ancestor], ancestor),
        ):
            propagation_distance = ancestor_distances[ancestor_id]
            pair_key = (source_id, ancestor_id)
            record = pair_records.setdefault(
                pair_key,
                {
                    source_column: source_id,
                    disease_column: ancestor_id,
                    "is_original": pair_key in original_pair_set,
                    "is_propagated": True,
                    "n_supporting_child_diseases": 0,
                    "supporting_child_diseases": [],
                    "min_propagation_distance": propagation_distance,
                },
            )

            record["is_propagated"] = True
            record["n_supporting_child_diseases"] += 1
            record["supporting_child_diseases"].append(disease_id)

            if record["min_propagation_distance"] == "":
                record["min_propagation_distance"] = propagation_distance
            else:
                record["min_propagation_distance"] = min(
                    int(record["min_propagation_distance"]),
                    propagation_distance,
                )

            propagation_detail_rows.append(
                {
                    source_column: source_id,
                    disease_column: ancestor_id,
                    "propagated_from_disease_id": disease_id,
                    "propagation_distance": propagation_distance,
                    "already_present_as_original": pair_key in original_pair_set,
                }
            )

    propagated_df = pd.DataFrame(pair_records.values())
    propagated_df["supporting_child_diseases"] = propagated_df["supporting_child_diseases"].apply(
        lambda disease_ids: json.dumps(sorted(set(disease_ids))) if disease_ids else "[]"
    )
    propagated_df = propagated_df.sort_values(
        [disease_column, source_column],
        ascending=[True, True],
    ).reset_index(drop=True)

    propagation_details_df = pd.DataFrame(propagation_detail_rows)
    if not propagation_details_df.empty:
        propagation_details_df = propagation_details_df.sort_values(
            [disease_column, source_column, "propagated_from_disease_id", "propagation_distance"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)

    return propagated_df, propagation_details_df


def write_outputs(
    propagated_df: pd.DataFrame,
    propagation_details_df: pd.DataFrame,
    output_path: Path,
    details_output_path: Path,
) -> None:
    """Write propagated associations and propagation details to disk."""
    propagated_df.to_csv(output_path, sep="\t", index=False)
    propagation_details_df.to_csv(details_output_path, sep="\t", index=False)
    logger.info("Wrote propagated associations to %s", output_path)
    logger.info("Wrote propagation details to %s", details_output_path)


def main() -> None:
    """Coordinate argument parsing, propagation, and output writing."""
    args = parse_args()
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    output_path = args.output if args.output else Path(f"{args.prefix}.propagated.tsv")
    details_output_path = (
        args.details_output
        if args.details_output
        else Path(f"{args.prefix}.propagation_details.tsv")
    )

    associations_df = load_associations(
        associations_path=args.associations,
        source_column=args.source_column,
        disease_column=args.disease_column,
        sep=args.sep,
    )
    disorder_subtype_df = load_disorder_subtype_df(args.subtype_file)
    parent_map = build_parent_map(disorder_subtype_df)
    get_ancestors = make_ancestor_getter(parent_map)

    propagated_df, propagation_details_df = propagate_disease_associations(
        associations_df=associations_df,
        parent_map=parent_map,
        get_ancestors=get_ancestors,
        source_column=args.source_column,
        disease_column=args.disease_column,
    )

    logger.info("Original unique associations: %d", len(associations_df[[args.source_column, args.disease_column]].drop_duplicates()))
    logger.info("Propagated unique associations: %d", len(propagated_df))
    logger.info("Propagation detail rows: %d", len(propagation_details_df))

    write_outputs(
        propagated_df=propagated_df,
        propagation_details_df=propagation_details_df,
        output_path=output_path,
        details_output_path=details_output_path,
    )


if __name__ == "__main__":
    # sys.argv = [ "propagate_disease_associations.py",
    #     "--associations", "../../data/nedrexdb_licensed/drug_has_indication.csv",
    #     "--subtype-file", "../../data/nedrexdb_licensed/disorder_is_subtype_of_disorder.csv",
    #     "--source-column", "sourceDomainId",
    #     "--disease-column", "targetDomainId",
    #     "--sep", ",",
    #     "--prefix", "drug_has_indication",
    #     "-l", "DEBUG",
    # ]



    main()
