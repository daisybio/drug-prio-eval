#!/usr/bin/env python3
"""
Helpers for loading drug indication and disorder hierarchy inputs.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def _resolve_csv_path(path_or_dir: str | Path, expected_filename: str) -> Path:
    """
    Resolve a CSV path from either a direct file path or a base directory.

    Parameters
    ----------
    path_or_dir : str | Path
        Either a path to the CSV itself or a directory containing it.
    expected_filename : str
        The filename to append when `path_or_dir` points to a directory.

    Returns
    -------
    Path
        Resolved path to the requested CSV file.
    """
    raw_path = Path(path_or_dir).expanduser()
    csv_path = raw_path / expected_filename if raw_path.suffix == "" else raw_path
    csv_path = csv_path.resolve()

    if not csv_path.exists() or not csv_path.is_file():
        message = f"CSV not found: {csv_path}"
        logger.error(message)
        raise FileNotFoundError(message)

    return csv_path


def _validate_columns(
    df: pd.DataFrame,
    required_columns: Iterable[str],
    csv_path: Path,
) -> None:
    """
    Validate that a DataFrame contains the required columns.
    """
    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        message = (
            f"Missing required columns in {csv_path.name}: {missing}. "
            f"Available columns: {list(df.columns)}"
        )
        logger.error(message)
        raise ValueError(message)


def _load_csv(
    csv_path: Path,
    required_columns: Iterable[str],
    **read_csv_kwargs,
) -> pd.DataFrame:
    """
    Load and validate a CSV file.
    """
    logger.info("Loading %s", csv_path)
    df = pd.read_csv(csv_path, **read_csv_kwargs)
    _validate_columns(df, required_columns, csv_path)
    logger.info("Loaded %d rows from %s", len(df), csv_path.name)
    return df


def load_disorder_df(path_or_dir: str | Path) -> pd.DataFrame:
    """
    Load the disorder node table.

    Required columns
    ----------------
    - primaryDomainId
    - displayName
    """
    csv_path = _resolve_csv_path(path_or_dir, "disorder.csv")
    return _load_csv(
        csv_path,
        required_columns=("primaryDomainId", "displayName"),
    )


def load_drug_has_indication_df(path_or_dir: str | Path) -> pd.DataFrame:
    """
    Load the drug-to-disease indication edge table.

    Required columns
    ----------------
    - sourceDomainId
    - targetDomainId
    """
    csv_path = _resolve_csv_path(path_or_dir, "drug_has_indication.csv")
    return _load_csv(
        csv_path,
        required_columns=("sourceDomainId", "targetDomainId"),
    )


def load_disorder_subtype_df(path_or_dir: str | Path) -> pd.DataFrame:
    """
    Load the disorder subtype edge table.

    Required columns
    ----------------
    - sourceDomainId
    - targetDomainId
    """
    csv_path = _resolve_csv_path(path_or_dir, "disorder_is_subtype_of_disorder.csv")
    return _load_csv(
        csv_path,
        required_columns=("sourceDomainId", "targetDomainId"),
    )


def load_indication_hierarchy_inputs(
    nedrex_db_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the three core inputs needed for indication-hierarchy analysis.

    Parameters
    ----------
    nedrex_db_path : str | Path
        Directory containing the NeDRex CSV exports.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        `(disorder_df, drug_has_indication_df, disorder_subtype_df)`
    """
    disorder_df = load_disorder_df(nedrex_db_path)
    drug_has_indication_df = load_drug_has_indication_df(nedrex_db_path)
    disorder_subtype_df = load_disorder_subtype_df(nedrex_db_path)
    return disorder_df, drug_has_indication_df, disorder_subtype_df


def make_ancestor_getter(parent_map: dict[str, set[str]]):
    """
    Build a cached ancestor resolver bound to a specific parent map.

    Parameters
    ----------
    parent_map : dict[str, set[str]]
        Mapping from child disorder ID to its immediate parent disorder IDs.

    Returns
    -------
    callable
        Function taking `disease_id` and returning all reachable ancestors.
    """
    @lru_cache(maxsize=None)
    def _walk(disease_id: str) -> tuple[str, ...]:
        ancestors = set()
        for parent_id in parent_map.get(disease_id, set()):
            ancestors.add(parent_id)
            ancestors.update(_walk(parent_id))
        return tuple(sorted(ancestors))

    def get_ancestors(disease_id: str) -> set[str]:
        """
        Return the transitive set of ancestor disorders for a disease.

        Parameters
        ----------
        disease_id : str
            MONDO disease identifier whose ancestors should be collected.

        Returns
        -------
        set[str]
            All reachable parent disorders in the subtype hierarchy.
        """
        return set(_walk(disease_id))

    return get_ancestors


def make_descendant_getter(child_map: dict[str, set[str]]):
    """
    Build a cached descendant resolver bound to a specific child map.

    Parameters
    ----------
    child_map : dict[str, set[str]]
        Mapping from parent disorder ID to its immediate child disorder IDs.

    Returns
    -------
    callable
        Function taking `disease_id` and returning all reachable descendants.
    """
    @lru_cache(maxsize=None)
    def _walk(disease_id: str) -> tuple[str, ...]:
        descendants = set()
        for child_id in child_map.get(disease_id, set()):
            descendants.add(child_id)
            descendants.update(_walk(child_id))
        return tuple(sorted(descendants))

    def get_descendants(disease_id: str) -> set[str]:
        """
        Return the transitive set of descendant disorders for a disease.

        Parameters
        ----------
        disease_id : str
            MONDO disease identifier whose descendants should be collected.

        Returns
        -------
        set[str]
            All reachable child disorders in the subtype hierarchy.
        """
        return set(_walk(disease_id))

    return get_descendants


def get_ancestors(disease_id: str, parent_map: dict[str, set[str]]) -> set[str]:
    """
    Convenience wrapper for one-off ancestor queries.

    For repeated lookups on the same hierarchy, prefer `make_ancestor_getter`
    so the cache persists across calls.
    """
    return make_ancestor_getter(parent_map)(disease_id)


def get_descendants(disease_id: str, child_map: dict[str, set[str]]) -> set[str]:
    """
    Convenience wrapper for one-off descendant queries.

    For repeated lookups on the same hierarchy, prefer `make_descendant_getter`
    so the cache persists across calls.
    """
    return make_descendant_getter(child_map)(disease_id)


__all__ = [
    "load_disorder_df",
    "load_drug_has_indication_df",
    "load_disorder_subtype_df",
    "load_indication_hierarchy_inputs",
    "make_ancestor_getter",
    "make_descendant_getter",
    "get_ancestors",
    "get_descendants",
]
