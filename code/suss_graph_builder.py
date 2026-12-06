"""
Canonical Frozen Graph Builder & Louvain Partitioning Module (SUSS Effector Atlas).

Guarantees 100% identical node ordering, undirected edge collapse, regime weight columns,
R3 endpoint-excluding Jaccard bridge pruning, non-isolated Louvain execution, deterministic
community ID assignment, and edge/membership SHA-256 digests across main and Pareto analyses.
"""
from __future__ import annotations

import hashlib
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

SEED_PRIMARY = 20261203
SEEDS_5AUDIT = [20261203, 20261204, 20261205, 20261206, 20261207]


def collapse_undirected_edges(
    nodes_set: set[str],
    edges_df: pd.DataFrame,
    weight_col: str,
) -> dict[tuple[str, str], float]:
    pair_w: dict[tuple[str, str], float] = {}
    for q, t, w in zip(edges_df["query"], edges_df["target"], edges_df[weight_col]):
        qs, ts = str(q), str(t)
        if qs == ts or qs not in nodes_set or ts not in nodes_set:
            continue
        a, b = (qs, ts) if qs < ts else (ts, qs)
        wf = float(w)
        if wf > pair_w.get((a, b), -1.0):
            pair_w[(a, b)] = wf
    return pair_w


def prune_r3_bridges_endpoint_excluded(
    nodes: list[str],
    edges_dict: dict[tuple[str, str], float],
    min_deg: int = 3,
    jacc_cutoff: float = 0.10,
) -> tuple[dict[tuple[str, str], float], int]:
    """Remove edges with min(deg[u], deg[v]) >= min_deg and endpoint-excluding Jaccard < jacc_cutoff."""
    G = nx.Graph()
    G.add_nodes_from(sorted(nodes))
    for (a, b), wf in sorted(edges_dict.items()):
        G.add_edge(a, b, weight=wf)
    deg = dict(G.degree())
    nbrs = {u: set(G.neighbors(u)) for u in G.nodes()}
    kept: dict[tuple[str, str], float] = {}
    n_pruned = 0
    for (u, v), wf in sorted(edges_dict.items()):
        if min(deg[u], deg[v]) >= min_deg:
            nu, nv = nbrs[u] - {v}, nbrs[v] - {u}
            union_sz = len(nu | nv)
            jacc = (len(nu & nv) / union_sz) if union_sz > 0 else 0.0
            if jacc < jacc_cutoff:
                n_pruned += 1
                continue
        kept[(u, v)] = wf
    return kept, n_pruned


def build_frozen_louvain_partition(
    nodes: list[str],
    edges_dict: dict[tuple[str, str], float],
    resolution: float = 1.0,
    seed: int = SEED_PRIMARY,
) -> tuple[dict[str, str], nx.Graph, str, str]:
    """
    Build undirected graph on sorted nodes, run Louvain strictly on the non-isolated
    subgraph, assign deterministic IDs (C0001.. descending size then smallest acc;
    SINGLE_<acc> for isolated nodes), and return (assign, G, edge_sha256, mem_sha256).
    """
    sorted_nodes = sorted(nodes)
    G = nx.Graph()
    for n in sorted_nodes:
        G.add_node(n)
    sorted_edges = sorted(edges_dict.items())
    for (a, b), wf in sorted_edges:
        G.add_edge(a, b, weight=float(wf))

    non_iso = [n for n in sorted_nodes if G.degree(n) > 0]
    G_sub = G.subgraph(non_iso).copy()
    comms = nx.community.louvain_communities(G_sub, weight="weight", resolution=resolution, seed=seed)
    comms_sorted = sorted([sorted(c) for c in comms], key=lambda c: (-len(c), c[0]))

    assign: dict[str, str] = {}
    for idx, members in enumerate(comms_sorted, start=1):
        cid = f"C{idx:04d}"
        for m in members:
            assign[m] = cid
    for n in sorted_nodes:
        if n not in assign:
            assign[n] = f"SINGLE_{n}"

    edge_payload = "\n".join(f"{a}\t{b}\t{wf:.6f}" for (a, b), wf in sorted_edges).encode("utf-8")
    mem_payload = "\n".join(f"{n}\t{assign[n]}" for n in sorted_nodes).encode("utf-8")
    return assign, G, hashlib.sha256(edge_payload).hexdigest(), hashlib.sha256(mem_payload).hexdigest()


def evaluate_partition_metrics(
    nodes: list[str],
    edges_dict: dict[tuple[str, str], float],
    assign: dict[str, str],
    hsf_map: dict[str, str],
    top_map: dict[str, str],
    r1_same_hsf_n: int,
    r1_cross_top_n: int,
    r1_sametop_diffhsf_n: int,
) -> dict:
    n_same_hsf = n_st_dh = n_diff_top = 0
    for u, v in edges_dict:
        hu, hv = hsf_map.get(u), hsf_map.get(v)
        if hu and hv:
            if hu == hv:
                n_same_hsf += 1
            elif top_map[u] == top_map[v]:
                n_st_dh += 1
            else:
                n_diff_top += 1

    comm_members: dict[str, list[str]] = {}
    for n in nodes:
        comm_members.setdefault(assign[n], []).append(n)

    n_sing = sum(1 for cid in comm_members if cid.startswith("SINGLE_"))
    n_ge2_ann = n_mix_top = n_mem_in_mix = 0
    w_pur_num = w_pur_den = 0
    for cid, mems in comm_members.items():
        tops = [top_map[n] for n in mems if n in top_map]
        if len(tops) >= 2:
            n_ge2_ann += 1
            cnts = Counter(tops)
            w_pur_num += cnts.most_common(1)[0][1]
            w_pur_den += len(tops)
            if len(cnts) >= 2:
                n_mix_top += 1
                n_mem_in_mix += len(mems)

    return {
        "n_edges": len(edges_dict),
        "n_comms": len(comm_members),
        "n_singletons": n_sing,
        "pct_singletons": round(100.0 * n_sing / len(nodes), 2),
        "n_comms_ge2_ann": n_ge2_ann,
        "n_mixed_top_comms": n_mix_top,
        "n_proteins_in_mixed_top": n_mem_in_mix,
        "pct_proteins_in_mixed_top": round(100.0 * n_mem_in_mix / len(nodes), 2),
        "weighted_top_purity": round(w_pur_num / w_pur_den, 4) if w_pur_den else np.nan,
        "same_hsf_edges": n_same_hsf,
        "same_hsf_retention_pct": round(100.0 * n_same_hsf / r1_same_hsf_n, 2),
        "sametop_diffhsf_edges": n_st_dh,
        "sametop_diffhsf_ratio_pct": round(100.0 * n_st_dh / r1_sametop_diffhsf_n, 2),
        "cross_top_edges": n_diff_top,
        "cross_top_survival_pct": round(100.0 * n_diff_top / r1_cross_top_n, 2),
    }


def compute_5seed_stability(nodes: list[str], edges_dict: dict[tuple[str, str], float], primary_assign: dict[str, str]) -> dict:
    sorted_nodes = sorted(nodes)
    p_vec = [primary_assign[n] for n in sorted_nodes]
    aris = []
    for sd in SEEDS_5AUDIT[1:]:
        a_sd, _, _, _ = build_frozen_louvain_partition(sorted_nodes, edges_dict, seed=sd)
        aris.append(float(adjusted_rand_score(p_vec, [a_sd[n] for n in sorted_nodes])))
    return {
        "min_5seed_ari": round(min(aris), 4),
        "mean_5seed_ari": round(float(np.mean(aris)), 4),
    }
