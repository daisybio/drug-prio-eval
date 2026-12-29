"""Shared plotting constants and helpers for multirun prioritization analyses."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

MODULE_ORDER = ["diamond", "domino", "no_tool", "robust", "rwr"]
SEEDS_FIRST_MODULE_ORDER = ["no_tool"] + [module for module in MODULE_ORDER if module != "no_tool"]
PRIORITIZATION_ORDER = ["degree", "harmonic_centrality", "trustrank", "network_proximity"]
TARGET_SCOPE_ORDER = ["direct_targets_only", "direct_and_indirect_targets"]
APPROVAL_SCOPE_ORDER = ["approved_only", "all_drugs"]

MODULE_LABELS = {
    "diamond": "DIAMOnD",
    "domino": "DOMINO",
    "no_tool": "Seeds",
    "robust": "ROBUST",
    "rwr": "RWR",
}

PRIORITIZATION_LABELS = {
    "degree": "Degree",
    "harmonic_centrality": "Harmonic",
    "trustrank": "TrustRank",
    "network_proximity": "Proximity",
}

TARGET_SCOPE_LABELS = {
    "direct_targets_only": "Direct targets only",
    "direct_and_indirect_targets": "Direct + indirect targets",
}

APPROVAL_SCOPE_LABELS = {
    "approved_only": "Approved only",
    "all_drugs": "All drugs",
}
BASE_MD = {"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None}


def install_savefig_metadata() -> None:
    """Install deterministic metadata defaults for matplotlib PDF outputs.

    Returns:
        None.
    """
    original_plt_savefig = plt.savefig
    original_fig_savefig = Figure.savefig

    def plt_savefig(fname, *args, **kwargs):
        kwargs["metadata"] = {**BASE_MD, **(kwargs.get("metadata") or {})}
        return original_plt_savefig(fname, *args, **kwargs)

    def fig_savefig(self, fname, *args, **kwargs):
        kwargs["metadata"] = {**BASE_MD, **(kwargs.get("metadata") or {})}
        return original_fig_savefig(self, fname, *args, **kwargs)

    plt.savefig = plt_savefig
    Figure.savefig = fig_savefig
