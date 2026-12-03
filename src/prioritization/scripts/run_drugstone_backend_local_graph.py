#!/usr/bin/env python3

"""Run Drugst.One backend scoring on a locally prepared GraphML PPI/PDI graph."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import graph_tool.all as gt
import graph_tool.centrality as gtc
import graph_tool.topology as gtt
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_DRUGSTONE_BACKEND_ROOT = WORKSPACE_ROOT / "drugstone-backend"

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare/reuse local Drugst.One GraphML PPI/PDI inputs, then run "
            "Drugst.One backend TrustRank on the resulting graph-tool graph."
        )
    )
    parser.add_argument("--ppi", required=True, type=Path, help="Drugst.One protein-protein GraphML.")
    parser.add_argument("--pdi", required=True, type=Path, help="Drugst.One protein-drug GraphML.")
    parser.add_argument("--drugs", required=True, type=Path, help="Drug metadata CSV.")
    parser.add_argument("--module", required=True, type=Path, help="Disease module node TSV.")
    parser.add_argument("--prepared-prefix", required=True, type=Path, help="Prefix for prepared local graph outputs.")
    parser.add_argument("-o", "--output", required=True, type=Path, help="Output Drugst.One-style drug CSV.")
    parser.add_argument("--id-space", required=True, choices=("uniprot", "entrez", "ensembl", "symbol"))
    parser.add_argument("--algorithm", choices=("trustrank",), default="trustrank")
    parser.add_argument("--includeIndirectDrugs", action="store_true")
    parser.add_argument("--includeNonApprovedDrugs", action="store_true")
    parser.add_argument("--result-size", "--result_size", dest="result_size", type=int, default=20000)
    parser.add_argument("--damping-factor", "--damping_factor", dest="damping_factor", type=float, default=0.85)
    parser.add_argument("--hub-penalty", "--hub_penalty", dest="hub_penalty", type=float, default=0.0)
    parser.add_argument("--max-deg", "--max_deg", dest="max_deg", type=int, default=sys.maxsize)
    parser.add_argument("--force-prepare", action="store_true", help="Rebuild the prepared merged graph.")
    parser.add_argument(
        "--drugstone-backend-root",
        type=Path,
        default=DEFAULT_DRUGSTONE_BACKEND_ROOT,
        help="Local checkout of drugstone-backend.",
    )
    parser.add_argument(
        "-l",
        "--log-level",
        choices=("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"),
        default="INFO",
    )
    return parser.parse_args()


def repo_path(path: Path) -> Path:
    """Resolve repo-relative paths while still accepting absolute paths."""
    if path.is_absolute():
        return path
    cwd_path = path.resolve()
    if cwd_path.exists():
        return cwd_path
    return (REPO_ROOT / path).resolve()


def import_drugstone_backend(backend_root: Path):
    backend_root = repo_path(backend_root)
    if not backend_root.exists():
        raise FileNotFoundError(f"Drugst.One backend checkout not found: {backend_root}")
    sys.path.insert(0, str(backend_root))

    from tasks.util.edge_weights import edge_weights
    from tasks.util.read_graph_tool_graph import read_graph_tool_graph
    return edge_weights, read_graph_tool_graph


def prepare_local_graph(args: argparse.Namespace) -> Path:
    from src.prioritization.prepare_drug_prioritization_inputs import (
        main as prepare_drug_prioritization_inputs,
    )

    prefix = repo_path(args.prepared_prefix)
    merged_graph = Path(f"{prefix}.drug_prioritization.gt")
    if merged_graph.exists() and not args.force_prepare:
        logger.info("Reusing prepared merged graph: %s", merged_graph)
        return merged_graph

    prefix.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Preparing local GraphML PPI/PDI graph at prefix: %s", prefix)
    prepare_drug_prioritization_inputs(
        argparse.Namespace(
            ppi=repo_path(args.ppi),
            pdi=repo_path(args.pdi),
            drugs=repo_path(args.drugs),
            prefix=str(prefix),
            id_space=args.id_space,
            includeNonApprovedDrugs=args.includeNonApprovedDrugs,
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
    )
    return merged_graph


def add_backend_aliases(graph: gt.Graph) -> gt.Graph:
    """Add the vertex properties used by Drugst.One backend helpers."""
    if "internal_id" not in graph.vp:
        internal_id = graph.new_vertex_property("string")
        source_prop = graph.vp["id"] if "id" in graph.vp else graph.vp["name"]
        for vertex in graph.vertices():
            internal_id[vertex] = str(source_prop[vertex])
        graph.vp["internal_id"] = internal_id

    if "status" not in graph.vp:
        status = graph.new_vertex_property("string")
        for vertex in graph.vertices():
            status[vertex] = ""
        graph.vp["status"] = status

    return graph


def load_module_ids(module_path: Path) -> list[str]:
    module_df = pd.read_csv(module_path, sep="\t", dtype=str).fillna("")
    if "name" not in module_df.columns:
        raise ValueError(f"Module table is missing required 'name' column: {module_path}")
    module_ids = module_df["name"].tolist()
    if not module_ids:
        raise ValueError(f"Module table has no node names: {module_path}")
    return module_ids


def run_backend_trustrank(
    graph: gt.Graph,
    module_ids: list[str],
    args: argparse.Namespace,
    edge_weights,
    read_graph_tool_graph,
) -> pd.DataFrame:
    graph, seed_ids, drug_ids = read_graph_tool_graph(
        graph,
        module_ids,
        args.id_space,
        args.max_deg,
        args.includeIndirectDrugs,
        args.includeNonApprovedDrugs,
        "drug",
    )
    logger.info(
        "Backend graph contains %d vertices, %d edges, %d seeds, and %d candidate drugs",
        graph.num_vertices(),
        graph.num_edges(),
        len(seed_ids),
        len(drug_ids),
    )

    trust = graph.new_vertex_property("double")
    trust.a[seed_ids] = 1.0 / len(seed_ids)
    weights = edge_weights(graph, args.hub_penalty, inverse=True)
    scores = gtc.pagerank(graph, damping=args.damping_factor, pers=trust, weight=weights)
    result = scores_to_result_subgraph(
        graph=graph,
        seed_ids=seed_ids,
        drug_ids=drug_ids,
        scores=scores,
        result_size=args.result_size,
        filter_paths=True,
    )
    return build_drugstone_download_table(graph, scores, result)


def scores_to_result_subgraph(
    graph: gt.Graph,
    seed_ids: list[int],
    drug_ids: list[int],
    scores: gt.VertexPropertyMap,
    result_size: int,
    filter_paths: bool,
) -> dict:
    """Small local copy of Drugst.One's shortest-path result-subgraph logic."""
    candidates = [(node, scores[node]) for node in drug_ids if scores[node] > 0]
    best_candidates = [
        item[0]
        for item in sorted(candidates, key=lambda item: item[1], reverse=True)[:result_size]
    ]

    seed_id_set = set(seed_ids)
    returned_nodes = set(seed_ids)
    returned_edges = set()
    accepted_candidates = set()
    intermediate_nodes = set()

    for candidate in best_candidates:
        distances = gtt.shortest_distance(graph, candidate, seed_ids)
        closest_distance_mean = sum(distances) / len(distances) if filter_paths else None

        for index, seed_id in enumerate(seed_ids):
            if filter_paths and distances[index] > closest_distance_mean:
                continue

            vertices, edges = gtt.shortest_path(graph, candidate, seed_id)
            if path_contains_other_drug_or_seed(graph, vertices, candidate, seed_id, seed_id_set):
                continue

            candidate_id = str(graph.vp["internal_id"][int(candidate)])
            accepted_candidates.add(candidate_id)

            for vertex in vertices:
                vertex_index = int(vertex)
                if vertex_index not in returned_nodes:
                    if vertex != candidate:
                        intermediate_nodes.add(str(graph.vp["internal_id"][vertex_index]))
                    returned_nodes.add(vertex_index)

            for edge in edges:
                source_index = int(edge.source())
                target_index = int(edge.target())
                if source_index not in returned_nodes or target_index not in returned_nodes:
                    continue
                edge_key = tuple(sorted((source_index, target_index)))
                returned_edges.add(edge_key)

    intermediate_nodes.difference_update(accepted_candidates)
    return {
        "network": {
            "nodes": [str(graph.vp["internal_id"][node]) for node in returned_nodes],
            "edges": [
                {
                    "from": str(graph.vp["internal_id"][source]),
                    "to": str(graph.vp["internal_id"][target]),
                }
                for source, target in returned_edges
            ],
        },
        "intermediate_nodes": sorted(intermediate_nodes),
        "target_nodes": sorted(accepted_candidates),
    }


def path_contains_other_drug_or_seed(
    graph: gt.Graph,
    vertices: list[gt.Vertex],
    candidate: gt.Vertex,
    seed_id: int,
    seed_ids: set[int],
) -> bool:
    for vertex in vertices:
        vertex_index = int(vertex)
        if graph.vp["type"][vertex_index] == "drug" and vertex != candidate:
            return True
        if vertex_index in seed_ids and vertex_index != seed_id:
            return True
    return False


def build_drugstone_download_table(
    graph: gt.Graph,
    scores: gt.VertexPropertyMap,
    result: dict,
) -> pd.DataFrame:
    accepted_drugs = set(result["target_nodes"])
    vertex_by_internal_id = {
        str(graph.vp["internal_id"][vertex]): vertex
        for vertex in graph.vertices()
    }

    has_edges_to = {drug_id: set() for drug_id in accepted_drugs}
    for edge in result["network"]["edges"]:
        source = str(edge["from"])
        target = str(edge["to"])
        if source in accepted_drugs:
            has_edges_to[source].add(target)
        if target in accepted_drugs:
            has_edges_to[target].add(source)

    raw_scores = {
        drug_id: float(scores[vertex_by_internal_id[drug_id]])
        for drug_id in accepted_drugs
        if drug_id in vertex_by_internal_id
    }
    max_score = max(raw_scores.values()) if raw_scores else 0.0

    rows = []
    for drug_id in accepted_drugs:
        vertex = vertex_by_internal_id.get(drug_id)
        if vertex is None:
            logger.warning("Accepted drug %s is absent from the backend graph", drug_id)
            continue
        normalized_score = raw_scores[drug_id] / max_score if max_score > 0 else 0.0
        rows.append(
            {
                "drugId": drug_id,
                "label": str(graph.vp["name"][vertex]) if "name" in graph.vp else drug_id,
                "status": str(graph.vp["status"][vertex]) if "status" in graph.vp else "",
                "drugstoneType": str(graph.vp["type"][vertex]) if "type" in graph.vp else "drug",
                "score": round(normalized_score, 4),
                "hasEdgesTo": str(sorted(has_edges_to.get(drug_id, set()))),
                "isResult": True,
                "isConnector": False,
            }
        )

    return (
        pd.DataFrame(
            rows,
            columns=[
                "drugId",
                "label",
                "status",
                "drugstoneType",
                "score",
                "hasEdgesTo",
                "isResult",
                "isConnector",
            ],
        )
        .sort_values(["score", "drugId"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )


def main(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    sys.path.insert(0, str(REPO_ROOT))
    edge_weights, read_graph_tool_graph = import_drugstone_backend(args.drugstone_backend_root)

    merged_graph_path = prepare_local_graph(args)
    graph = add_backend_aliases(gt.load_graph(str(merged_graph_path)))
    module_ids = load_module_ids(repo_path(args.module))
    result_df = run_backend_trustrank(
        graph,
        module_ids,
        args,
        edge_weights=edge_weights,
        read_graph_tool_graph=read_graph_tool_graph,
    )

    output = repo_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output, index=False)
    logger.info("Wrote %d Drugst.One backend-scored drugs to %s", len(result_df), output)


if __name__ == "__main__":
    sys.argv = [
        "run_drugstone_backend_local_graph.py",
        "--ppi",
        "data/drugstone_unlicensed/NeDRex_2.1.52_protein-protein-interaction_download.graphml",
        "--pdi",
        "data/drugstone_unlicensed/NeDRex_2.1.52_protein-drug-interaction_download.graphml",
        "--drugs",
        "data/nedrexDB_unlicensed/drug.csv",
        "--module",
        "results/dmd_mondo_0004975_alzheimer_limited_indirect/uniprot/modules/tsv_nodes/seeds_uniprot.nedrex.reviewed_proteins_exp.UniProtKB-AC.robust.nodes.tsv",
        "--prepared-prefix",
        "results/offline_drug_prioritization_preprocessed_limited/uniprot/NeDRex_2.1.52_protein-protein-interaction_download.graphml",
        "--output",
        "results/dmd_mondo_0004975_alzheimer_limited_indirect/uniprot/drug_prioritization/offline_drugstone_backend/seeds_uniprot.nedrex.reviewed_proteins_exp.UniProtKB-AC.robust.trustrank.csv",
        "--id-space",
        "uniprot",
        "--algorithm",
        "trustrank",
        "--includeIndirectDrugs",
        "--includeNonApprovedDrugs",
        "--result-size",
        "20000",
        "-l",
        "INFO",
    ]
    main(parse_args())
