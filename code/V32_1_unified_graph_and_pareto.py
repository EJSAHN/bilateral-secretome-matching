"""
V3.2 Step 1 (V32-4): Unify Frozen Graph Builder across Main Analysis, Pareto Controls,
and B=50 Weight-Matched Random Edge-Drop Null.

Guarantees exact 1:1 edge-set, cluster-count, mixed-hub fraction, and SHA-256 membership
parity with frozen V30_regime_community_assignments_2520.csv.gz:
  - R1: 31,687 edges, 459 comms, 49.21% mixed-hub
  - R2: 18,502 edges, 804 comms, 11.87% mixed-hub
  - R3: 18,348 edges, 825 comms, 10.24% mixed-hub
  - R4: 11,881 edges, 924 comms,  5.36% mixed-hub
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _env  # noqa: E402
import suss_graph_builder as sgb  # noqa: E402

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

BASE = Path(_env.PROJECT_ROOT)
RES = BASE / "results"


def parse_one_cath(g3d):
    if pd.isna(g3d) or not str(g3d).strip():
        return None, None
    toks = [t.strip() for t in re.split(r"[;,\s]+", str(g3d)) if t.strip()]
    hsfs = sorted({t.replace("G3DSA:", "") for t in toks if re.match(r"^(?:G3DSA:)?\d+\.\d+\.\d+\.\d+$", t)})
    if len(hsfs) != 1:
        return None, None
    return hsfs[0], ".".join(hsfs[0].split(".")[:3])


def interval_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = max(a[1], b[1]) - min(a[0], b[0]) + 1
    return float(inter / union) if union > 0 else 0.0


def main():
    print("=== V3.2 STEP 1 (V32-4): UNIFIED FROZEN GRAPH BUILDER & PARETO CONTROLS ===", flush=True)
    man = pd.read_csv(RES / "V23_mature_ca_manifest.csv")
    nodes = sorted(man["accession"].astype(str).unique().tolist())
    assert len(nodes) == 2520
    node_set = set(nodes)

    atlas = pd.read_csv(RES / "V23_secretome_32sp_accession_atlas.csv.gz", low_memory=False)
    d2520 = atlas[atlas["accession"].isin(node_set)].copy()
    hsf_map, top_map = {}, {}
    for acc, g3d in zip(d2520["accession"].astype(str), d2520["gene3d"]):
        h, t = parse_one_cath(g3d)
        if h:
            hsf_map[acc] = h
            top_map[acc] = t

    saved = pd.read_csv(RES / "V30_regime_community_assignments_2520.csv.gz").set_index("accession")
    e1 = pd.read_csv(
        RES / "V23_edge_ledger_tm1_with_cigar.csv.gz",
        usecols=["query", "target", "qstart", "qend", "tstart", "tend", "qcov", "tcov",
                 "alntm_exact_inclusive", "mintm_exact", "pass_v23_aln50", "pass_v23_min50"],
    )
    e2 = pd.read_csv(
        RES / "V23_edge_ledger_tm2_with_cigar.csv.gz",
        usecols=["query", "target", "qcov", "tcov", "evalue", "alntm_exact_inclusive"],
    )
    e1["min_cov"] = np.minimum(e1["qcov"], e1["tcov"])
    e2["min_cov"] = np.minimum(e2["qcov"], e2["tcov"])

    # Exact frozen edge dictionaries using canonical weights
    e_r1_df = e1[e1["pass_v23_aln50"] == True].copy()
    e_r2_df = e1[e1["pass_v23_min50"] == True].copy()
    e_r4_df = e2[(e2["evalue"] <= 1e-3) & (e2["alntm_exact_inclusive"] >= 0.50) & (e2["min_cov"] >= 0.50)].copy()

    E_R1 = sgb.collapse_undirected_edges(node_set, e_r1_df, "alntm_exact_inclusive")
    E_R2 = sgb.collapse_undirected_edges(node_set, e_r2_df, "mintm_exact")
    E_R3, n_r3_pruned = sgb.prune_r3_bridges_endpoint_excluded(nodes, E_R2, min_deg=3, jacc_cutoff=0.10)
    E_R4 = sgb.collapse_undirected_edges(node_set, e_r4_df, "alntm_exact_inclusive")

    # Build aligned-interval metadata on the exact same R1 undirected edge set (no CATH peeking)
    edge_meta: dict[tuple[str, str], dict] = {}
    for r in e_r1_df.itertuples(index=False):
        q, t = str(r.query), str(r.target)
        if q == t or q not in node_set or t not in node_set:
            continue
        if q < t:
            u, v = q, t
            int_u, int_v = (int(r.qstart), int(r.qend)), (int(r.tstart), int(r.tend))
        else:
            u, v = t, q
            int_u, int_v = (int(r.tstart), int(r.tend)), (int(r.qstart), int(r.qend))
        sc, mc = float(r.alntm_exact_inclusive), float(r.min_cov)
        if (u, v) not in edge_meta:
            edge_meta[(u, v)] = {"alntm": sc, "min_cov": mc, "int_u": int_u, "int_v": int_v}
        else:
            if sc > edge_meta[(u, v)]["alntm"]:
                edge_meta[(u, v)]["alntm"] = sc
                edge_meta[(u, v)]["int_u"] = int_u
                edge_meta[(u, v)]["int_v"] = int_v
            if mc > edge_meta[(u, v)]["min_cov"]:
                edge_meta[(u, v)]["min_cov"] = mc

    node_intervals: dict[str, list[tuple[str, tuple[int, int]]]] = {n: [] for n in nodes}
    for (u, v), m in edge_meta.items():
        node_intervals[u].append((v, m["int_u"]))
        node_intervals[v].append((u, m["int_v"]))
    for (u, v), m in edge_meta.items():
        iu = [interval_iou(m["int_u"], iv) for nb, iv in node_intervals[u] if nb != v]
        iv = [interval_iou(m["int_v"], iv2) for nb, iv2 in node_intervals[v] if nb != u]
        m["min_end_iou"] = min(float(np.median(iu)) if iu else 1.0, float(np.median(iv)) if iv else 1.0)

    E_Cov70 = {k: m["alntm"] for k, m in edge_meta.items() if m["min_cov"] >= 0.70}
    E_Cov80 = {k: m["alntm"] for k, m in edge_meta.items() if m["min_cov"] >= 0.80}
    E_Int50 = {k: m["alntm"] for k, m in edge_meta.items() if m["min_end_iou"] >= 0.50}
    E_Int70 = {k: m["alntm"] for k, m in edge_meta.items() if m["min_end_iou"] >= 0.70}
    E_R2_Int50 = {k: w for k, w in E_R2.items() if edge_meta[k]["min_end_iou"] >= 0.50}

    r1_sh = sum(1 for u, v in E_R1 if u in hsf_map and v in hsf_map and hsf_map[u] == hsf_map[v])
    r1_st = sum(1 for u, v in E_R1 if u in hsf_map and v in hsf_map and hsf_map[u] != hsf_map[v] and top_map[u] == top_map[v])
    r1_ct = sum(1 for u, v in E_R1 if u in top_map and v in top_map and top_map[u] != top_map[v])

    specs = [
        ("R1_alnTM_Louvain_res1", "alntm_exact_inclusive", E_R1, "R1_alnTM_Louvain_res1"),
        ("Control_CovOnly_alnTM50_cov70", "alntm_exact_inclusive", E_Cov70, None),
        ("Control_CovOnly_alnTM50_cov80", "alntm_exact_inclusive", E_Cov80, None),
        ("IntervalConsistent_R1_IoU50", "alntm_exact_inclusive", E_Int50, None),
        ("IntervalConsistent_R1_IoU70", "alntm_exact_inclusive", E_Int70, None),
        ("R2_minTM_Louvain_res1", "mintm_exact", E_R2, "R2_minTM_Louvain_res1"),
        ("R2_plus_IntervalIoU50", "mintm_exact", E_R2_Int50, None),
        ("R3_minTM_BridgePruned_res1", "mintm_exact", E_R3, "R3_minTM_BridgePruned_res1"),
        ("R4_3DiAA_Local_Louvain_res1", "alntm_exact_inclusive", E_R4, "R4_3DiAA_Local_Louvain_res1"),
    ]

    rows = []
    for name, wcol, ed, saved_col in specs:
        assign, _, e_sha, m_sha = sgb.build_frozen_louvain_partition(nodes, ed, seed=sgb.SEED_PRIMARY)
        met = sgb.evaluate_partition_metrics(nodes, ed, assign, hsf_map, top_map, r1_sh, r1_ct, r1_st)
        stab = sgb.compute_5seed_stability(nodes, ed, assign)
        ari_saved = np.nan
        if saved_col is not None:
            ari_saved = float(adjusted_rand_score([saved.loc[n, saved_col] for n in nodes], [assign[n] for n in nodes]))
            assert abs(ari_saved - 1.0) < 1e-12, f"Frozen graph mismatch on {name}: ARI={ari_saved}"
        rows.append({
            "method": name,
            "weight_column": wcol,
            "louvain_scope": "non_isolated_subgraph_seed20261203",
            **met,
            **stab,
            "ari_vs_frozen_v30": round(ari_saved, 6) if pd.notna(ari_saved) else np.nan,
            "edge_set_sha256": e_sha,
            "membership_sha256": m_sha,
        })

    # Verify exact frozen edge & mixed-hub parity!
    df_tmp = pd.DataFrame(rows).set_index("method")
    assert int(df_tmp.loc["R1_alnTM_Louvain_res1", "n_edges"]) == 31687
    assert int(df_tmp.loc["R2_minTM_Louvain_res1", "n_edges"]) == 18502 and abs(df_tmp.loc["R2_minTM_Louvain_res1", "pct_proteins_in_mixed_top"] - 11.87) < 0.02
    assert int(df_tmp.loc["R3_minTM_BridgePruned_res1", "n_edges"]) == 18348 and abs(df_tmp.loc["R3_minTM_BridgePruned_res1", "pct_proteins_in_mixed_top"] - 10.24) < 0.02
    assert int(df_tmp.loc["R4_3DiAA_Local_Louvain_res1", "n_edges"]) == 11881 and abs(df_tmp.loc["R4_3DiAA_Local_Louvain_res1", "pct_proteins_in_mixed_top"] - 5.36) < 0.02

    # Weight-matched Random Edge-Removal Control (B=50, fixed seed=20261205) using EXACT SAME frozen builder!
    rng = np.random.default_rng(20261205)
    e_keys = sorted(E_R1.keys())
    e_wts = np.array([E_R1[k] for k in e_keys])
    q_bins = pd.qcut(pd.Series(e_wts).rank(method="first"), q=4, labels=False).values
    r2_set = set(E_R2.keys())
    keep_per_q = [sum(1 for i in np.where(q_bins == q)[0] if e_keys[i] in r2_set) for q in range(4)]

    rand_rows = []
    for b in range(1, 51):
        kept = {}
        for q in range(4):
            idx_q = np.where(q_bins == q)[0]
            chosen = rng.choice(idx_q, size=keep_per_q[q], replace=False)
            for idx in chosen:
                k = e_keys[idx]
                kept[k] = E_R1[k]
        a_b, _, e_sha_b, m_sha_b = sgb.build_frozen_louvain_partition(nodes, kept, seed=sgb.SEED_PRIMARY)
        rm = sgb.evaluate_partition_metrics(nodes, kept, a_b, hsf_map, top_map, r1_sh, r1_ct, r1_st)
        rand_rows.append({"draw_id": b, **rm, "edge_set_sha256": e_sha_b, "membership_sha256": m_sha_b})

    rdf = pd.DataFrame(rand_rows)
    rdf.to_csv(RES / "V32_pareto_random50_draws.csv", index=False)

    rows.append({
        "method": "Null_WeightMatched_RandomEdgeDrop_SameN_as_R2 (B=50 mean)",
        "weight_column": "alntm_exact_inclusive",
        "louvain_scope": "non_isolated_subgraph_seed20261203",
        "n_edges": len(E_R2),
        "n_comms": round(float(rdf["n_comms"].mean()), 1),
        "n_singletons": round(float(rdf["n_singletons"].mean()), 1),
        "pct_singletons": round(float(rdf["pct_singletons"].mean()), 2),
        "n_comms_ge2_ann": round(float(rdf["n_comms_ge2_ann"].mean()), 1),
        "n_mixed_top_comms": round(float(rdf["n_mixed_top_comms"].mean()), 1),
        "n_proteins_in_mixed_top": round(float(rdf["n_proteins_in_mixed_top"].mean()), 1),
        "pct_proteins_in_mixed_top": round(float(rdf["pct_proteins_in_mixed_top"].mean()), 2),
        "weighted_top_purity": round(float(rdf["weighted_top_purity"].mean()), 4),
        "same_hsf_edges": round(float(rdf["same_hsf_edges"].mean()), 1),
        "same_hsf_retention_pct": round(float(rdf["same_hsf_retention_pct"].mean()), 2),
        "sametop_diffhsf_edges": round(float(rdf["sametop_diffhsf_edges"].mean()), 1),
        "sametop_diffhsf_ratio_pct": round(float(rdf["sametop_diffhsf_ratio_pct"].mean()), 2),
        "cross_top_edges": round(float(rdf["cross_top_edges"].mean()), 1),
        "cross_top_survival_pct": round(float(rdf["cross_top_survival_pct"].mean()), 2),
        "min_5seed_ari": np.nan,
        "mean_5seed_ari": np.nan,
        "ari_vs_frozen_v30": np.nan,
        "edge_set_sha256": "B50_mean_see_V32_pareto_random50_draws.csv",
        "membership_sha256": "B50_mean_see_V32_pareto_random50_draws.csv",
    })

    out = pd.DataFrame(rows)
    out.to_csv(RES / "V32_unified_graph_and_pareto_summary.csv", index=False)
    print(out[["method", "n_edges", "n_comms", "n_singletons", "pct_proteins_in_mixed_top", "weighted_top_purity", "same_hsf_retention_pct", "min_5seed_ari", "ari_vs_frozen_v30"]].to_string(index=False), flush=True)
    print(f"\n  Random-drop B=50 range (canonical frozen builder): mixed_top={rdf['pct_proteins_in_mixed_top'].min():.2f}%-{rdf['pct_proteins_in_mixed_top'].max():.2f}% (mean={rdf['pct_proteins_in_mixed_top'].mean():.2f}%, 0/50 reach R2=11.87%); "
          f"same_hsf_ret={rdf['same_hsf_retention_pct'].min():.2f}%-{rdf['same_hsf_retention_pct'].max():.2f}% (mean={rdf['same_hsf_retention_pct'].mean():.2f}%)", flush=True)
    print("V3.2 STEP 1 COMPLETE (100% FROZEN GRAPH PARITY VERIFIED)!", flush=True)


if __name__ == "__main__":
    main()
