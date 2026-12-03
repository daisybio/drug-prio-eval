#!/usr/bin/env python3
"""Calculate indication coverage of the approved-only and all-drug backgrounds.

For each scope, the numerator is the number of unique background drugs with an
indication for at least one disease in that scope's disease cohort. The
denominator is the number of unique drugs in the corresponding run background.
This is cohort-wide coverage, not the per-disease positive prevalence used when
interpreting random-ranking difficulty.
"""

import argparse
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_INDICATIONS = REPO_ROOT / "data/nedrexdb_licensed/drug_has_indication.csv"
DEFAULT_APPROVED_DISEASES = (
    REPO_ROOT / "data/input/disorder_sets/disorders_with_disgenet_seeds_and_approved_target_drugs.csv"
)
DEFAULT_ALL_DISEASES = (
    REPO_ROOT / "data/input/disorder_sets/disorders_with_disgenet_seeds_and_target_drugs.csv"
)
DEFAULT_APPROVED_BACKGROUND = (
    REPO_ROOT
    / "results/disorders_with_disgenet_seeds_and_target_drugs_direct_approved"
    / "drug_prioritization/offline_inputs/string.human_links_v12_0_min700.Entrez.drug_background.tsv"
)
DEFAULT_ALL_BACKGROUND = (
    REPO_ROOT
    / "results/disorders_with_disgenet_seeds_and_target_drugs_direct_nonapproved"
    / "drug_prioritization/offline_inputs/string.human_links_v12_0_min700.Entrez.drug_background.tsv"
)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drug-indications", type=Path, default=DEFAULT_INDICATIONS)
    parser.add_argument("--approved-diseases", type=Path, default=DEFAULT_APPROVED_DISEASES)
    parser.add_argument("--approved-background", type=Path, default=DEFAULT_APPROVED_BACKGROUND)
    parser.add_argument("--all-diseases", type=Path, default=DEFAULT_ALL_DISEASES)
    parser.add_argument("--all-background", type=Path, default=DEFAULT_ALL_BACKGROUND)
    return parser.parse_args()


def load_disease_ids(path: Path) -> set[str]:
    return set(pd.read_csv(path, header=None, usecols=[0], dtype=str)[0].dropna())


def load_background_drug_ids(path: Path) -> set[str]:
    background = pd.read_csv(path, sep="\t", usecols=["drug_id"], dtype=str)
    return {
        drug_id if drug_id.startswith("drugbank.") else f"drugbank.{drug_id}"
        for drug_id in background["drug_id"].dropna()
    }


def calculate_coverage(
    scope: str,
    indications: pd.DataFrame,
    disease_ids: set[str],
    background_drug_ids: set[str],
) -> dict:
    drugs_indicated_for_cohort = set(
        indications.loc[
            indications["targetDomainId"].isin(disease_ids),
            "sourceDomainId",
        ]
    )
    indicated_background_drugs = background_drug_ids.intersection(drugs_indicated_for_cohort)
    background_count = len(background_drug_ids)

    return {
        "scope": scope,
        "diseases": len(disease_ids),
        "indicated_background_drugs": len(indicated_background_drugs),
        "background_drugs": background_count,
        "coverage_percent": 100 * len(indicated_background_drugs) / background_count,
    }


def main():
    args = parse_arguments()
    indications = pd.read_csv(
        args.drug_indications,
        usecols=["sourceDomainId", "targetDomainId"],
        dtype=str,
    )

    rows = [
        calculate_coverage(
            "approved_only",
            indications,
            load_disease_ids(args.approved_diseases),
            load_background_drug_ids(args.approved_background),
        ),
        calculate_coverage(
            "all_drugs",
            indications,
            load_disease_ids(args.all_diseases),
            load_background_drug_ids(args.all_background),
        ),
    ]
    print(pd.DataFrame(rows).to_csv(sep="\t", index=False, float_format="%.2f"), end="")


if __name__ == "__main__":
    main()
