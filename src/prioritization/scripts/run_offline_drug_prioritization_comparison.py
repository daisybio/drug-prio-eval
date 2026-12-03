#!/usr/bin/env python3

"""Run offline drug prioritization over existing Drugst.One comparison outputs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_RESULT_ROOTS = [
    REPO_ROOT / "results/dmd_mondo_0004975_alzheimer_limited",
    REPO_ROOT / "results/dmd_mondo_0004975_alzheimer_limited_indirect",
]
DEFAULT_PREPROCESSED_ROOT = REPO_ROOT / "results/offline_drug_prioritization_preprocessed_limited"
NAMESPACE_TO_ID_SPACE = {
    "entrez": "entrez",
    "ensembl": "ensembl",
    "symbol": "symbol",
    "uniprot": "uniprot",
}
ALGORITHMS = ("trustrank", "harmonic_centrality", "degree")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare offline PDI/PPI prioritization graphs once per network and "
            "run offline drug prioritization for existing module TSVs."
        )
    )
    parser.add_argument(
        "--result-root",
        action="append",
        type=Path,
        dest="result_roots",
        help=(
            "Existing pipeline result root. Can be passed multiple times. "
            "Defaults to the direct and indirect Alzheimer comparison roots."
        ),
    )
    parser.add_argument(
        "--pdi",
        type=Path,
        default=REPO_ROOT / "data/drugstone_unlicensed/NeDRex_2.1.52_protein-drug-interaction_download.graphml",
        help="NeDRex drug_has_target table.",
    )
    parser.add_argument(
        "--drugs",
        type=Path,
        default=REPO_ROOT / "data/nedrexDB_unlicensed/drug.csv",
        help="NeDRex drug metadata table.",
    )
    parser.add_argument(
        "--preprocessed-root",
        type=Path,
        default=DEFAULT_PREPROCESSED_ROOT,
        help=(
            "Shared cache for prepared PPI + PDI graph-tool graphs. This is "
            "reused across direct and indirect result roots."
        ),
    )
    parser.add_argument(
        "--namespace",
        choices=sorted(NAMESPACE_TO_ID_SPACE),
        action="append",
        dest="namespaces",
        help="Namespace directory to run. Can be passed multiple times. Defaults to all found.",
    )
    parser.add_argument(
        "--algorithm",
        choices=ALGORITHMS,
        action="append",
        dest="algorithms",
        help="Algorithm to run. Can be passed multiple times. Defaults to trustrank, harmonic_centrality, degree.",
    )
    parser.add_argument(
        "--result-size",
        type=int,
        default=None,
        help="Number of ranked drugs to write per result. If omitted, write all ranked drugs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=True,
        help="Re-run jobs even if expected output files already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned work without running commands.",
    )
    return parser.parse_args()


def discover_namespaces(result_root: Path, requested: list[str] | None) -> list[str]:
    if requested:
        return requested
    return sorted(
        path.name
        for path in result_root.iterdir()
        if path.is_dir() and path.name in NAMESPACE_TO_ID_SPACE
    )


def network_stem(network_path: Path) -> str:
    return network_path.name.removesuffix(".gt")


def module_network_stem(module_path: Path, namespace: str, network_stems: list[str]) -> str | None:
    prefix = f"seeds_{namespace}."
    name = module_path.name.removesuffix(".nodes.tsv")
    if not name.startswith(prefix):
        return None

    body = name[len(prefix):]
    for candidate in sorted(network_stems, key=len, reverse=True):
        if body.startswith(f"{candidate}."):
            return candidate
    return None


def prepare_graph(
    network_path: Path,
    namespace: str,
    output_dir: Path,
    pdi_path: Path,
    drugs_path: Path,
    force: bool,
    dry_run: bool,
) -> Path:
    stem = network_stem(network_path)
    prefix = output_dir / stem
    merged_graph = Path(f"{prefix}.drug_prioritization.gt")

    if merged_graph.exists() and not force:
        return merged_graph

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    args = argparse.Namespace(
        ppi=network_path.resolve(),
        pdi=pdi_path.resolve(),
        drugs=drugs_path.resolve(),
        prefix=str(prefix.resolve()),
        id_space=NAMESPACE_TO_ID_SPACE[namespace],
        includeNonApprovedDrugs=True,
        approved_match="approved",
        pdi_drug_column="sourceDomainId",
        pdi_protein_column="targetDomainId",
        drug_id_column="primaryDomainId",
        drug_name_column="displayName",
        drug_groups_column="drugGroups",
        drug_background_output=None,
        pdi_graph_output=None,
        merged_graph_output=None,
        log_level="INFO",
    )
    if dry_run:
        print(f"prepare {namespace}: {network_path} -> {merged_graph}")
    else:
        from src.prioritization.prepare_drug_prioritization_inputs import (
            main as prepare_drug_prioritization_inputs,
        )

        prepare_drug_prioritization_inputs(args)
    return merged_graph


def run_prioritization(
    module_path: Path,
    graph_path: Path,
    algorithm: str,
    output_dir: Path,
    include_indirect: bool,
    result_size: int | None,
    force: bool,
    dry_run: bool,
) -> Path:
    module_stem = module_path.name.removesuffix(".nodes.tsv")
    output = output_dir / f"{module_stem}.{algorithm}.csv"

    if output.exists() and not force:
        return output

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    prefix = output_dir / module_stem
    args = argparse.Namespace(
        drug_prioritization_graph=str(graph_path.resolve()),
        module=str(module_path.resolve()),
        algorithm=algorithm,
        prefix=str(prefix.resolve()),
        ranking_output=output.resolve(),
        drug_predictions_output=None,
        includeIndirectDrugs=include_indirect,
        result_size=result_size,
        damping_factor=0.85,
        log_level="INFO",
    )
    if dry_run:
        indirect_label = "indirect" if include_indirect else "direct"
        limit_label = "all" if result_size is None else str(result_size)
        print(f"prioritize {algorithm}/{indirect_label}/{limit_label}: {module_path} -> {output}")
    else:
        from src.prioritization.drug_prioritization_graphtool import main as run_drug_prioritization

        run_drug_prioritization(args)
    return output


def run_result_root(
    result_root: Path,
    namespaces: list[str] | None,
    algorithms: list[str],
    pdi_path: Path,
    drugs_path: Path,
    preprocessed_root: Path,
    result_size: int | None,
    force: bool,
    dry_run: bool,
) -> None:
    include_indirect = result_root.name.endswith("_indirect")  # TODO: not working
    for namespace in discover_namespaces(result_root, namespaces):
        namespace_root = result_root / namespace
        network_dir = namespace_root / "input/networks"
        module_dir = namespace_root / "modules/tsv_nodes"
        output_root = namespace_root / "drug_prioritization/offline_drug_prioritization"
        prepared_dir = preprocessed_root / namespace

        networks = sorted({network_stem(path): path for path in network_dir.glob("*.gt")}.values())
        modules = sorted(module_dir.glob("*.nodes.tsv"))
        if not networks or not modules:
            print(f"Skipping {namespace_root}: missing .gt networks or module TSVs")
            continue

        network_stems = [network_stem(path) for path in networks]
        graph_by_network = {}
        for network_path in tqdm(networks, desc=f"prepare {result_root.name}/{namespace}"):
            graph_by_network[network_stem(network_path)] = prepare_graph(
                network_path=Path("/Users/simon/PycharmProjects/drug-repurposing/drug-prio-eval/data/drugstone_unlicensed/NeDRex_2.1.52_protein-protein-interaction_download.graphml"),
                namespace=namespace,
                output_dir=prepared_dir,
                pdi_path=pdi_path,
                drugs_path=drugs_path,
                force=force,
                dry_run=dry_run,
            )

        jobs = []
        for module_path in modules:
            matched_network = module_network_stem(module_path, namespace, network_stems)
            if matched_network is None:
                print(f"Could not match module to network, skipping: {module_path}")
                continue
            for algorithm in algorithms:
                jobs.append((module_path, graph_by_network[matched_network], algorithm))

        for module_path, graph_path, algorithm in tqdm(
            jobs,
            desc=f"prioritize {result_root.name}/{namespace}",
        ):
            run_prioritization(
                module_path=module_path,
                graph_path=graph_path,
                algorithm=algorithm,
                output_dir=output_root,
                include_indirect=include_indirect and algorithm != "degree",
                result_size=result_size,
                force=force,
                dry_run=dry_run,
            )


def main() -> None:
    args = parse_args()
    result_roots = args.result_roots or DEFAULT_RESULT_ROOTS
    algorithms = args.algorithms or list(ALGORITHMS)

    for result_root in result_roots:
        run_result_root(
            result_root=result_root.resolve(),
            namespaces=args.namespaces,
            algorithms=algorithms,
            pdi_path=args.pdi.resolve(),
            drugs_path=args.drugs.resolve(),
            preprocessed_root=args.preprocessed_root.resolve(),
            result_size=args.result_size,
            force=args.force,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
