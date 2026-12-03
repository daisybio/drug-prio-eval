#!/usr/bin/env python3
"""Build disease-level MONDO hierarchy feature TSV."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

from drug_indication_hierarchy import make_ancestor_getter, make_descendant_getter


LOGGER = logging.getLogger(__name__)

DISEASE_CATEGORY_ROOTS = {
    "is_cancer": "mondo.0004992",
    "is_autoimmune_disease": "mondo.0007179",
    "is_infectious_disease": "mondo.0005550",
}


def setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MONDO hierarchy features for all disorders.")
    parser.add_argument("--disorder-csv", required=True, type=Path)
    parser.add_argument("--disorder-is-subtype-of-disorder-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--relations-output", required=True, type=Path)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level.",
    )
    return parser.parse_args()


def serialize_ids(values: set[str]) -> str:
    """Return a deterministic compact JSON representation of MONDO IDs."""
    return json.dumps(sorted(values), separators=(",", ":"))


def build_mondo_hierarchy_tables(
    disorder_csv: Path,
    subtype_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    LOGGER.info("Reading disorders from %s", disorder_csv)
    disease_ids = pd.read_csv(disorder_csv, usecols=["primaryDomainId"])["primaryDomainId"]
    LOGGER.info("Reading MONDO subtype edges from %s", subtype_csv)
    subtype_df = pd.read_csv(subtype_csv, usecols=["sourceDomainId", "targetDomainId"])

    parent_map = subtype_df.groupby("sourceDomainId")["targetDomainId"].apply(set).to_dict()
    child_map = subtype_df.groupby("targetDomainId")["sourceDomainId"].apply(set).to_dict()
    LOGGER.info(
        "Built hierarchy maps from %d subtype edges: %d diseases with parents, %d diseases with children",
        len(subtype_df),
        len(parent_map),
        len(child_map),
    )

    get_ancestors = make_ancestor_getter(parent_map)
    get_descendants = make_descendant_getter(child_map)

    @lru_cache(maxsize=None)
    def get_depths(disease_id: str) -> tuple[int, int]:
        parents = parent_map.get(disease_id, set())
        if not parents:
            return 0, 0
        parent_depths = [get_depths(parent_id) for parent_id in parents]
        return min(depth[0] for depth in parent_depths) + 1, max(depth[1] for depth in parent_depths) + 1

    feature_rows = []
    relation_rows = []
    LOGGER.info("Computing MONDO hierarchy features for %d diseases", len(disease_ids))
    for disease_id in disease_ids:
        min_depth, max_depth = get_depths(disease_id)
        parents = parent_map.get(disease_id, set())
        children = child_map.get(disease_id, set())
        ancestors = get_ancestors(disease_id)
        descendants = get_descendants(disease_id)
        feature_rows.append({
            "disease_id": disease_id,
            "mondo_min_depth": min_depth,
            "mondo_max_depth": max_depth,
            "mondo_num_parents": len(parents),
            "mondo_num_ancestors": len(ancestors),
            "mondo_num_children": len(children),
            "mondo_num_descendants": len(descendants),
            **{
                category: disease_id == root_id or root_id in ancestors
                for category, root_id in DISEASE_CATEGORY_ROOTS.items()
            },
        })
        relation_rows.append({
            "disease_id": disease_id,
            "mondo_parent_ids": serialize_ids(parents),
            "mondo_child_ids": serialize_ids(children),
            "mondo_ancestor_ids": serialize_ids(ancestors),
            "mondo_descendant_ids": serialize_ids(descendants),
        })

    features = pd.DataFrame(feature_rows)
    relations = pd.DataFrame(relation_rows)
    relation_to_count = {
        "mondo_parent_ids": "mondo_num_parents",
        "mondo_child_ids": "mondo_num_children",
        "mondo_ancestor_ids": "mondo_num_ancestors",
        "mondo_descendant_ids": "mondo_num_descendants",
    }
    for relation_column, count_column in relation_to_count.items():
        observed_counts = relations[relation_column].map(lambda value: len(json.loads(value)))
        if not observed_counts.equals(features[count_column]):
            raise AssertionError(f"{relation_column} lengths do not match {count_column}")

    return features, relations


def main() -> None:
    sys.argv = ["build_mondo_hierarchy_features.py",
                "--disorder-csv", "../../data/nedrexDB_licensed/disorder.csv",
                "--disorder-is-subtype-of-disorder-csv",
                "../../data/nedrexDB_licensed/disorder_is_subtype_of_disorder.csv",
                "--output", "../../data/input/mondo_hierarchy_features.tsv",
                "--relations-output", "../../data/input/mondo_hierarchy_relations.tsv.gz"]
    args = parse_args()
    setup_logging(args.log_level)
    features, relations = build_mondo_hierarchy_tables(
        args.disorder_csv,
        args.disorder_is_subtype_of_disorder_csv,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Writing %d rows and %d columns to %s", len(features), len(features.columns), args.output)
    features.to_csv(args.output, sep="\t", index=False)
    args.relations_output.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info(
        "Writing %d rows and %d columns to %s",
        len(relations),
        len(relations.columns),
        args.relations_output,
    )
    relations.to_csv(args.relations_output, sep="\t", index=False, compression="infer")


if __name__ == "__main__":
    main()
